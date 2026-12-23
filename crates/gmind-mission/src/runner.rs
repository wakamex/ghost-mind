//! Safe mission runner with `--dry-run`, anti-sun shade parking, continuous threat checks,
//! and live `ghost-world` backup execution (escape to shade / consumable wrap on preemption).

use crate::daemon::{
    EventSignals, LIGHT_SECOND_M, LIGHT_YEAR_M, LeaseHeartbeat, extract_system_security,
    park_requested, stop_requested, swap_requested,
};
use crate::duel::DuelPolicy;
use crate::exec::ExecContext;
use crate::exec::beam::Faces;
use crate::exec::combat::FightTrack;
use crate::exec::craft::start_job;
use crate::exec::harvest::RocksSeen;
use crate::exec::dock::{docked, is_full_hold_error, undock};
use crate::exec::fit::{
    execute_install, execute_install_exterior, execute_set_module_online, fit_collected,
};
use crate::fuel::{FuelPolicy, check_bingo_fuel_for_cast, compute_fuel_headroom};
use crate::exec::laid_cast::execute_laid_cast;
use crate::exec::leap::{LONGEST_LOOK_M, coast_tau_s};
use crate::exec::nav::{
    FLIGHTS_ASIDE, MULTIHOP_LEAP_MIN_M, NoWay, WaypointDetourHook, ensure_arrived, fly_aside, fly_into_shade,
    fly_point, order_flight, square_to, travel_near, travel_point_multihop, travel_to_gate,
};
use crate::exec::pace::{FIRST_OBJECT, Patience, SOON, Trend, arrival_due, up_to, wait_for};
use crate::exec::pickup::{come_into_reach, reel_in};
use crate::exec::route::fly_route;
use crate::exec::wreck::{RoundSoFar, own_objects};
use crate::guard::{
    NoShade, RecoverablePreemption, cast_to_cold_space, cool_and_wait_for_closed_chain, escape_into_shade,
    evaluate_guard_chain, step_aside,
};
use crate::group_fire::Exposure;
use crate::overlay::{AvoidZone, CrechePlan, avoided};
use crate::resolve::{
    DEFAULT_SHADE_CLEARANCE_M, ResolvedModule, add, compute_anti_sun_shade_point,
    find_nearest_occluder, norm, parse_vec3, place_told, resolve_mining_module, resolve_module,
    resolve_stargate, resolve_target, scale, sub,
};
use crate::safety::{
    SafetyLimits, SafetySnapshot, SafetyVerdict, build_live_world_state, certify_jump_live,
    company_refusals, ensure_certified, evaluate_backup_decision, evaluate_inflight, evaluate_preflight,
    read_safety_snapshot, stays_in_shade,
};
use ghost_world::cast::{
    CastProgress, CastQuoteVerdict, CastStatus, HOP_MIN_M, cast_arrival_failure_reason,
    evaluate_cast_quote, evaluate_hop_quote, next_cast_action, parse_cast_quote, parse_cast_status,
};
use crate::step::{MissionStep, ModuleTarget, Step, Target, TypeTarget, refuse_repeating};
use crate::telemetry::LogSink;
use anyhow::{Context, Result, bail};
use ghost_world::leap::simulate_leap_leg;
use ghost_world::safety_filter::{
    ChainState, ProposedAction, SafetyCalibration, SafetyContact, WorldState, is_weak_raider,
};
use ghost_world::shapes::{Vec3, cross, normalize, parse_id_string};
use ghost_world::thermal::predict_temp_after;
use gmind_client::GhostClient;
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use tokio::time::Instant;

/// Renew a held writer lease whenever this much time has elapsed inside a long poll loop.
const LEASE_RENEW_INTERVAL: Duration = Duration::from_secs(45);

/// Default gap (m) when flying to a coordinate or shade point.
pub(crate) const POINT_GAP_M: f64 = 50.0;
/// Default gap (m) when flying to a target object.
const OBJECT_GAP_M: f64 = 200.0;
/// Default search radius (m) for the `shade` step.
const DEFAULT_SHADE_SEARCH_M: f64 = 30_000.0;

/// Options controlling mission execution.
#[derive(Debug, Clone)]
pub struct RunOptions {
    /// When true, resolves targets and runs preflight checks without claiming a lease or moving.
    pub dry_run: bool,
    /// When true, allows `{"do": "call", ...}` steps to run.
    pub allow_raw_call: bool,
    /// When true (default), an in-flight threat or thermal abort executes the highest-ranked
    /// `ghost_world::safety_filter` backup plan (such as Thermal Salve + escape to shade or
    /// cold-space cast) before stopping. When false, stops immediately without moving.
    pub auto_escape: bool,
    /// When true (default) and `auto_escape` is true, recoverable safety-chain contacts (`Heat`,
    /// `StrainAndCorruption`, where `contact.drops_mission() == false`) escape to shade, cool down
    /// until `ghost_world::safety_filter::chain` closes, and automatically resume the interrupted
    /// mission step. Mission-dropping contacts (`Hit`, `Company`, nearby players) still abort.
    pub auto_resume: bool,
    /// Maximum automatic guard escape-and-resume cycles per step (default 3).
    pub max_guard_resumes: usize,
    /// Local private avoid/kill zones passed into `ghost_world::safety_filter`.
    pub avoid_zones: Vec<AvoidZone>,
    /// Safety thresholds checked before and during execution.
    pub limits: SafetyLimits,
    /// Poll interval while waiting for guided flight or wait steps.
    pub poll_interval: Duration,
    /// Maximum poll iterations for one guided flight leg before timing out.
    pub max_flight_polls: usize,
    /// Optional `watch.ndjson` telemetry sink for recording `psf_snapshot` certifier decisions.
    pub log: Option<LogSink>,
    /// Optional local persistent spatial atlas (remembered verified shades, stars, kill/hazard zones).
    pub atlas: Option<ghost_world::Atlas>,
    /// Override interval for periodic writer-lease renewal inside long poll loops (default 45 s).
    pub lease_renew_interval: Duration,
    /// True when an external dead-man lease watchdog (daemon Pipe 2) owns lease renewal, disabling
    /// conflicting inner 120 s `LeaseKeeper` renewals.
    pub external_lease_renewer: bool,
    /// Optional daemon control file checked between steps and inside poll loops so `--stop` halts
    /// active missions and crafts immediately.
    pub control_file: Option<PathBuf>,
    /// Optional Pipe 1 `EventSignals` feed for immediate combat-event preemption and wakeup.
    pub signals: Option<Arc<EventSignals>>,
    /// Optional external timed collision/octree detour hook (`--detour-hook CMD`).
    pub detour_hook: Option<WaypointDetourHook>,
    /// Optional F Prime dead-man heartbeat beaten by the owner loop so Pipe 2 renews the writer
    /// lease only while the controller is actively ticking.
    pub heartbeat: Option<Arc<LeaseHeartbeat>>,
    /// Optional `stack.toml` manifest path monitored while a mission step is running so removing
    /// `active_goal_id` from the manifest interrupts the running step immediately.
    pub stack_file: Option<PathBuf>,
    /// Mission ID in `stack_file` currently executing this delegated step. Leave unset for goals
    /// that are never listed there, such as the daemon's own `bingo-home` return.
    pub active_goal_id: Option<String>,
    /// Lets casts commit below the bingo-fuel floor because they are part of the trip home.
    pub exempt_from_bingo: bool,
    /// Optional local `ghost.duel_policy.v1` uncertainty-band duel policy.
    pub duel_policy: Option<Arc<DuelPolicy>>,
    /// Strictly opt-in toggle for policy-gated fight-back in `EscapeMode` (default `false`).
    pub fight_back: bool,
    /// Local bingo-fuel, home-return, and pre-emptive fuel-printing policy from `overlay.toml`.
    pub fuel_policy: FuelPolicy,
    /// Ways through the creches from `overlay.toml`.
    pub creches: BTreeMap<String, CrechePlan>,
    /// Where the beam last hit each rock. Runs with clones of the same options share it.
    pub faces: Arc<Faces>,
    /// Where the ship last saw each rock from, shared in the same way.
    pub rocks_seen: Arc<RocksSeen>,
    /// Where the ship was to find shade and stood in the sun, shared in the same way.
    pub no_shade: Arc<NoShade>,
    /// The wrecks that a round leaves out, because one before it has been to them.
    pub known_wrecks: Vec<String>,
    /// What the round under way has found, shared in the same way.
    pub round_so_far: Arc<RoundSoFar>,
    /// Where fight-back has seen the ship it shoots at, shared in the same way.
    pub fight_track: Arc<FightTrack>,
}

impl Default for RunOptions {
    fn default() -> Self {
        Self {
            dry_run: false,
            allow_raw_call: false,
            auto_escape: true,
            auto_resume: true,
            max_guard_resumes: 3,
            avoid_zones: Vec::new(),
            limits: SafetyLimits::default(),
            poll_interval: Duration::from_secs(2),
            max_flight_polls: 180,
            log: None,
            atlas: None,
            lease_renew_interval: LEASE_RENEW_INTERVAL,
            external_lease_renewer: false,
            control_file: None,
            signals: None,
            detour_hook: None,
            heartbeat: None,
            stack_file: None,
            active_goal_id: None,
            exempt_from_bingo: false,
            duel_policy: None,
            fight_back: false,
            fuel_policy: FuelPolicy::default(),
            creches: BTreeMap::new(),
            faces: Arc::default(),
            rocks_seen: Arc::default(),
            no_shade: Arc::default(),
            known_wrecks: Vec::new(),
            round_so_far: Arc::default(),
            fight_track: Arc::default(),
        }
    }
}

impl RunOptions {
    /// Adds the shade that the atlas knows of in this system, and leaves out where the ship found none.
    pub(crate) fn add_known_shade(&self, solar_system_id: u64, ws: &mut WorldState) {
        if let Some(ref atlas) = self.atlas {
            atlas.populate_world_state(solar_system_id, ws);
        }
        self.no_shade.leave_out(solar_system_id, ws);
    }

    /// Refuses a destination inside one of the `avoid_zones`. The way home stays open, and escapes do not
    /// ask.
    pub(crate) fn check_destination(&self, solar_system_id: u64, point: [f64; 3]) -> Result<()> {
        match avoided(&self.avoid_zones, solar_system_id, point) {
            Some(why) if !self.exempt_from_bingo => bail!(why),
            _ => Ok(()),
        }
    }
}

/// Hard timeout waiting for `cast_plot` alignment before aborting and failing cleanly.
const CAST_ALIGN_TIMEOUT: Duration = Duration::from_secs(60);
/// Time without angular alignment progress before re-issuing `cast_plot` once.
const CAST_TURN_STALL_TIMEOUT: Duration = Duration::from_secs(12);
/// Polls after which a plot that neither turns the ship nor gets closer is given up.
const STALLED_ALIGN_POLLS: usize = 2;
/// Hard timeout after `cast_commit` for charging/transit to begin (on-chain fuel reads take 5-18 s).
const CAST_CHARGE_START_TIMEOUT: Duration = Duration::from_secs(30);
/// Hard timeout after `cast_commit` for landing to complete.
const CAST_LAND_TIMEOUT: Duration = Duration::from_secs(240);

/// The reasons to end a step that come from events instead of a look.
const UNDER_FIRE: &str = "Pipe 1 combat event (under active fire)";
const LOCKED: &str = "Pipe 1 event (locked by another ship)";

/// Checks whether a manual `--stop`/`--park` control file or Pipe 1 combat event requires
/// immediate preemption during an active mission or stack run, and beats the F Prime heartbeat.
pub(crate) fn check_stop_or_combat_signal(options: &RunOptions) -> Option<(bool, String)> {
    if let Some(ref hb) = options.heartbeat {
        hb.beat();
    }
    if let Some(ref ctrl) = options.control_file {
        if let Some(reason) = stop_requested(ctrl) {
            return Some((true, format!("daemon stop requested: {reason}")));
        }
        if let Some(reason) = swap_requested(ctrl) {
            return Some((true, format!("daemon swap requested: {reason}")));
        }
        if let Some(reason) = park_requested(ctrl) {
            return Some((true, format!("daemon park requested: {reason}")));
        }
    }
    if let (Some(stack_path), Some(goal_id)) = (&options.stack_file, &options.active_goal_id)
        && stack_path.exists()
        && let Ok(sf) = crate::stack::load_stack_file(stack_path)
        && !sf.missions.iter().any(|m| m.id == *goal_id)
    {
        return Some((
            true,
            format!("mission \"{goal_id}\" removed from stack manifest"),
        ));
    }
    if let Some(ref sig) = options.signals {
        if sig.take_under_fire() {
            return Some((false, UNDER_FIRE.into()));
        }
        if sig.take_locked() {
            return Some((false, LOCKED.into()));
        }
    }
    None
}

/// Summary of a `ghost-world` emergency backup executed after an in-flight safety preemption.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BackupExecution {
    pub action: String,
    pub thermal_salve_used: bool,
    pub psyche_inoc_used: bool,
    pub leap_used: bool,
    pub cast_escaped: bool,
    pub power_restored: bool,
    pub destination: Option<[f64; 3]>,
    pub reached_shade: bool,
}

/// Renews a held writer lease periodically inside short-poll loops for standalone `run`/`apply`
/// invocations, and beats any attached daemon `LeaseHeartbeat` on every tick so Pipe 2 keeps
/// renewing the 30 s writer lease throughout long delegated steps.
pub(crate) struct LeaseKeeper {
    last_renew: Instant,
    interval: Duration,
    enabled: bool,
    heartbeat: Option<Arc<LeaseHeartbeat>>,
}

impl LeaseKeeper {
    pub fn for_options(options: &RunOptions) -> Self {
        Self {
            last_renew: Instant::now(),
            interval: options.lease_renew_interval,
            enabled: !options.external_lease_renewer,
            heartbeat: options.heartbeat.clone(),
        }
    }

    pub async fn tick(&mut self, client: &mut impl GhostClient) {
        if let Some(ref hb) = self.heartbeat {
            hb.beat();
        }
        if !self.enabled {
            return;
        }
        // A renewal that fails, as it can after a client freeze, is tried again at the next tick.
        if client.holds_lease()
            && self.last_renew.elapsed() >= self.interval
            && client.renew(120).await.is_ok()
        {
            self.last_renew = Instant::now();
        }
    }
}

/// Outcome recorded for one executed (or dry-run planned) mission step.
#[derive(Debug, Clone, Serialize)]
pub struct StepOutcome {
    pub index: usize,
    pub step: String,
    pub status: String,
    pub detail: Value,
}

/// Full report returned by `run_mission`.
#[derive(Debug, Clone, Serialize)]
pub struct RunReport {
    pub dry_run: bool,
    pub preflight: SafetySnapshot,
    pub steps: Vec<StepOutcome>,
}

/// Executes (or dry-runs) a mission against `client`.
///
/// The caller is responsible for claiming and releasing the writer lease when `dry_run` is false.
pub async fn run_mission(
    client: &mut impl GhostClient,
    steps: &[MissionStep],
    options: &RunOptions,
) -> Result<RunReport> {
    if steps.is_empty() {
        bail!("cannot run an empty mission");
    }
    if !options.dry_run {
        refuse_repeating(steps)?;
    }

    for (idx, ms) in steps.iter().enumerate() {
        if ms.risk.has_any() {
            bail!(
                "step {idx} ({}) carries risk-override fields; gmind refuses to widen safety limits",
                ms.step.kind()
            );
        }
        if let Step::Call { command, .. } = &ms.step {
            if crate::lint::is_forbidden_raw_command(command) {
                bail!("step {idx} uses forbidden command `{command}`; unconditionally refused");
            }
            if !options.allow_raw_call {
                bail!(
                    "step {idx} uses raw `call`; pass --allow-raw-call to run untyped catalog calls"
                );
            }
        }
    }

    let preflight = read_safety_snapshot(client, &options.limits).await?;
    if let SafetyVerdict::Refuse(reasons) = evaluate_preflight(&preflight, &options.limits) {
        bail!(
            "flight refused by safety preflight: {}",
            reasons.join("; ")
        );
    }

    let mut baseline_hull_damage = preflight.hull_damage;
    let mut outcomes = Vec::with_capacity(steps.len());

    for (idx, ms) in steps.iter().enumerate() {
        if !options.dry_run
            && let Some((is_stop, reason)) = check_stop_or_combat_signal(options)
        {
            let _ = client.call("stop", json!({})).await;
            if is_stop {
                bail!("mission stopped cleanly: {reason}");
            }
            let snap = read_safety_snapshot(client, &options.limits).await?;
            return Err(handle_inflight_abort(
                client,
                &snap,
                "aborted by Pipe 1 combat event",
                &[reason],
                options,
            )
            .await);
        }
        let outcome = if options.dry_run {
            plan_step_dry_run(client, idx, &ms.step, options).await?
        } else {
            execute_step_with_guard_resume(client, idx, &ms.step, &mut baseline_hull_damage, options)
                .await?
        };
        outcomes.push(outcome);
    }

    Ok(RunReport {
        dry_run: options.dry_run,
        preflight,
        steps: outcomes,
    })
}

async fn plan_step_dry_run(
    client: &mut impl GhostClient,
    idx: usize,
    step: &Step,
    options: &RunOptions,
) -> Result<StepOutcome> {
    let detail = match step {
        Step::Travel {
            target: Some(target),
            gap,
            shade,
            ..
        } => {
            let resolved = resolve_target(client, target).await?;
            if *shade == Some(true) {
                let geom = compute_anti_sun_shade_point(
                    client,
                    &resolved.ball_id,
                    gap.unwrap_or(DEFAULT_SHADE_CLEARANCE_M),
                )
                .await?;
                json!({
                    "action": "fly_to_shade",
                    "target_ball_id": resolved.ball_id,
                    "target_type": resolved.type_name,
                    "target_category": resolved.category_name,
                    "target_distance_m": resolved.distance_m.round(),
                    "shade_point": geom.shade_point,
                    "flight_distance_m": geom.distance_from_ship_m.round(),
                })
            } else {
                json!({
                    "action": "fly_to_object",
                    "target_ball_id": resolved.ball_id,
                    "target_type": resolved.type_name,
                    "distance_m": resolved.distance_m.round(),
                    "gap_m": gap.unwrap_or(OBJECT_GAP_M),
                })
            }
        }
        Step::Travel {
            point: Some(point),
            gap,
            ..
        }
        | Step::Route { point, gap } => json!({
            "action": "fly_to_point",
            "point": point,
            "gap_m": gap.unwrap_or(POINT_GAP_M),
        }),
        Step::Recharge { to } => {
            let vitals = client.call("get_vitals", json!({})).await?;
            let current = vitals["capacitor"].as_f64().unwrap_or(0.0);
            json!({"action": "recharge", "current_mj": current, "target_mj": to})
        }
        Step::TakeNearby {
            object_type,
            count,
            radius,
        } => {
            let r = radius.unwrap_or(30_000.0);
            let limit = count.unwrap_or(1);
            let nearby = client
                .call("list_nearby", json!({"distance": r, "skip_category_ids": [2]}))
                .await?;
            let found: Vec<String> = nearby["objects"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|o| {
                    o["type_name"]
                        .as_str()
                        .is_some_and(|n| n.eq_ignore_ascii_case(object_type))
                })
                .filter_map(|o| {
                    o["ball_id"]
                        .as_str()
                        .map(str::to_owned)
                        .or_else(|| o["ball_id"].as_u64().map(|n| n.to_string()))
                })
                .take(limit)
                .collect();
            json!({"action": "take_nearby", "type": object_type, "matched": found.len(), "targets": found})
        }
        Step::LootNearby {
            object_type,
            radius,
            ..
        } => {
            let r = radius.unwrap_or(30_000.0);
            let nearby = client
                .call("list_nearby", json!({"distance": r, "skip_category_ids": [2]}))
                .await?;
            let found = matching_loot_targets(&nearby, object_type.as_deref());
            json!({"action": "loot_nearby", "type": object_type, "matched": found.len(), "targets": found})
        }
        Step::Shade { radius, clearance } => {
            let temp = client.call("get_temperature", json!({})).await?;
            let ext = temp["external"].as_f64().unwrap_or(0.0);
            if ext < options.limits.sunlit_k {
                json!({"action": "already_shaded", "external_k": ext})
            } else {
                let occluder =
                    find_nearest_occluder(client, radius.unwrap_or(DEFAULT_SHADE_SEARCH_M)).await?;
                let geom = compute_anti_sun_shade_point(
                    client,
                    &occluder.ball_id,
                    clearance.unwrap_or(DEFAULT_SHADE_CLEARANCE_M),
                )
                .await?;
                json!({
                    "action": "fly_to_shade",
                    "occluder_ball_id": occluder.ball_id,
                    "occluder_type": occluder.type_name,
                    "shade_point": geom.shade_point,
                    "flight_distance_m": geom.distance_from_ship_m.round(),
                })
            }
        }
        Step::Wait { seconds } => json!({"action": "wait", "seconds": seconds}),
        Step::Use { item_type } => json!({"action": "use_item", "type": item_type}),
        Step::Refuel { amount, fuel_type, .. } => {
            json!({"action": "refuel", "amount": amount, "fuel_type": fuel_type})
        }
        Step::SetModuleOnline { module, online } => {
            let resolved = resolve_module(client, module).await?;
            json!({
                "action": "set_module_online",
                "module_id": resolved.module_id,
                "type_name": resolved.type_name,
                "online": online,
            })
        }
        Step::Dock { target, take, stay } => {
            let resolved = resolve_target(client, target).await?;
            json!({
                "action": "dock",
                "target_ball_id": resolved.ball_id,
                "target_type": resolved.type_name,
                "take": take,
                "stay": stay,
            })
        }
        Step::Undock {} => json!({"action": "undock"}),
        Step::BoardShip { target } => {
            let resolved = resolve_target(client, target).await?;
            json!({
                "action": "board_ship",
                "target_ball_id": resolved.ball_id,
                "target_name": resolved.name,
            })
        }
        Step::SetAssemblyPower { target, on } => {
            let resolved = resolve_target(client, target).await?;
            json!({
                "action": "set_assembly_power",
                "target_ball_id": resolved.ball_id,
                "target_name": resolved.name,
                "on": on,
            })
        }
        Step::SetAssemblyModuleOnline {
            target,
            module,
            online,
        } => {
            let resolved = resolve_target(client, target).await?;
            json!({
                "action": "set_assembly_module_online",
                "target_ball_id": resolved.ball_id,
                "target_name": resolved.name,
                "module": module.describe(),
                "online": online,
            })
        }
        Step::Install { module_type } => json!({"action": "install_module", "type": module_type}),
        Step::InstallExterior {
            module_type,
            facing,
        } => json!({"action": "install_exterior_module", "type": module_type, "facing": facing}),
        Step::Uninstall { module_type } => {
            json!({"action": "uninstall_module", "type": module_type})
        }
        Step::Cast {
            gate_to,
            point,
            target_id,
            refuel,
            ..
        } => {
            let dest = if let Some(g) = gate_to {
                let gate = resolve_stargate(client, g).await?;
                json!({"gate_to": g, "target_id": gate.target_id, "distance_m": gate.distance_m})
            } else if let Some(p) = point {
                json!({"point": p})
            } else {
                json!({"target_id": target_id})
            };
            json!({"action": "cast", "destination": dest, "refuel": refuel})
        }
        Step::LaidCast { system, point, size_ls, along } => {
            json!({"action": "laid_cast", "system": system, "point": point, "size_ls": size_ls, "along": along})
        }
        Step::Jump { gate_to, target } => {
            let dest = if let Some(g) = gate_to {
                let gate = resolve_stargate(client, g).await?;
                json!({"gate_to": g, "ball_id": gate.ball_id})
            } else if let Some(t) = target {
                let resolved = resolve_target(client, t).await?;
                json!({"ball_id": resolved.ball_id, "type": resolved.type_name})
            } else {
                json!(null)
            };
            json!({"action": "jump", "destination": dest})
        }
        Step::Harvest {
            kind,
            target,
            stock,
            max_cuts,
            ..
        } => {
            let miner = resolve_mining_module(client).await?;
            let rock = match target {
                Some(t) => resolve_target(client, t).await?,
                None => {
                    resolve_target(
                        client,
                        &Target::ByType(TypeTarget {
                            type_name: kind.clone(),
                            max_distance: None,
                        }),
                    )
                    .await?
                }
            };
            json!({
                "action": "harvest",
                "module": miner.type_name,
                "rock_ball_id": rock.ball_id,
                "stock": stock,
                "max_cuts": max_cuts,
            })
        }
        Step::Craft {
            module,
            module_id,
            recipe_id,
            runs,
            fit,
            ..
        } => {
            let mtarget = match (module, module_id) {
                (Some(m), _) => m.clone(),
                (None, Some(id)) => ModuleTarget::ById(*id),
                (None, None) => bail!("craft step {idx} requires module or module_id"),
            };
            let resolved = resolve_module(client, &mtarget).await?;
            json!({
                "action": "craft",
                "module": resolved.type_name,
                "module_id": resolved.module_id,
                "recipe_id": recipe_id,
                "runs": runs,
                "fit": fit,
            })
        }
        Step::FinishOrders { among_players } => {
            json!({"action": "finish_orders", "among_players": among_players})
        }
        Step::StaticCast { target } => {
            let resolved = resolve_target(client, target).await?;
            json!({
                "action": "static_cast",
                "target_ball_id": resolved.ball_id,
                "target_name": resolved.type_name,
            })
        }
        Step::ScoutSystem {
            expect_system,
            refuel,
        } => {
            json!({"action": "scout_system", "expect_system": expect_system, "refuel": refuel})
        }
        Step::Backtrack { distance, log_path } => {
            json!({"action": "backtrack", "distance": distance, "log_path": log_path})
        }
        Step::GoHome {
            system_id,
            system_name,
            point,
            refuel,
            shade,
        } => {
            json!({
                "action": "go_home",
                "system_id": system_id.or(options.fuel_policy.home_system_id),
                "system_name": system_name.as_deref().or(options.fuel_policy.home_system_name.as_deref()),
                "point": point.or(options.fuel_policy.home_point),
                "refuel": refuel,
                "shade": shade,
            })
        }
        Step::CrecheExit {} => {
            json!({"action": "creche_exit"})
        }
        Step::Extract {
            want,
            seconds,
            return_to,
            cast_to,
            cast_target_id,
            cast_away,
        } => {
            json!({
                "action": "extract",
                "want": want,
                "seconds": seconds,
                "return_to": return_to,
                "cast_to": cast_to,
                "cast_target_id": cast_target_id,
                "cast_away": cast_away,
            })
        }
        Step::WreckRound {
            lookouts,
            return_to,
            room,
            repeat,
            ..
        } => {
            json!({
                "action": "wreck_round",
                "lookouts": lookouts.len(),
                "return_to": return_to,
                "room": room,
                "repeat": repeat,
            })
        }
        Step::KiteDrill {
            weapon,
            types,
            max_shots,
            offline_after,
            ..
        } => {
            json!({
                "action": "kite_drill",
                "weapon": weapon.as_deref().unwrap_or("Railgun"),
                "types": types,
                "max_shots": max_shots.unwrap_or(5),
                "offline_after": offline_after,
            })
        }
        Step::Travel {
            target: None,
            point: None,
            ..
        } => {
            bail!("travel step {idx} requires either target or point")
        }
        Step::Call {
            command, arguments, ..
        } => {
            json!({"action": "call", "command": command, "arguments": arguments})
        }
    };

    Ok(StepOutcome {
        index: idx,
        step: step.kind().into(),
        status: "dry_run".into(),
        detail,
    })
}

/// Makes the future of a step on the heap. Made in `execute_step` itself, those of all kinds of steps would take their
/// room on the stack while any step runs.
fn on_heap<F: Future>(step: impl FnOnce() -> F) -> std::pin::Pin<Box<F>> {
    Box::pin(step())
}

pub(crate) async fn execute_step(
    client: &mut impl GhostClient,
    idx: usize,
    step: &Step,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<StepOutcome> {
    let named: Vec<[f64; 3]> = match step {
        Step::Travel { point: Some(point), .. } | Step::Route { point, .. } => vec![*point],
        Step::WreckRound { lookouts, .. } => lookouts.iter().map(|lookout| lookout.point).collect(),
        _ => Vec::new(),
    };
    if !named.is_empty() && !options.avoid_zones.is_empty() {
        let ship = client.call("get_ship_state", json!({})).await?;
        let system = ship["solar_system_id"].as_u64().unwrap_or(0);
        named.iter().try_for_each(|point| options.check_destination(system, *point))?;
    }
    let detail = match step {
        Step::Travel {
            target: Some(target),
            point: _,
            gap,
            shade,
        } => {
            let resolved = resolve_target(client, target).await?;
            if *shade == Some(true) {
                let clearance_m = gap.unwrap_or(DEFAULT_SHADE_CLEARANCE_M);
                let place = compute_anti_sun_shade_point(client, &resolved.ball_id, clearance_m).await?;
                let mut ctx = ExecContext::new(baseline_hull_damage, options);
                let flight = on_heap(|| fly_into_shade(client, place, clearance_m, POINT_GAP_M, &mut ctx));
                let mut flown = flight.await?;
                flown["target_ball_id"] = json!(resolved.ball_id);
                flown["target_type"] = json!(resolved.type_name);
                flown
            } else {
                let arrival = on_heap(|| fly_object_guarded(
                    client,
                    &resolved.ball_id,
                    gap.unwrap_or(OBJECT_GAP_M),
                    baseline_hull_damage,
                    options,
                ))
                .await?;
                ensure_arrived(client).await?;
                json!({
                    "target_ball_id": resolved.ball_id,
                    "target_type": resolved.type_name,
                    "external_k": arrival.external_k,
                })
            }
        }
        Step::Travel {
            point: Some(point),
            gap,
            ..
        } => {
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            on_heap(|| fly_point(client, *point, gap.unwrap_or(POINT_GAP_M), &mut ctx)).await?
        }
        Step::Route { point, gap } => {
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            on_heap(|| fly_route(client, *point, gap.unwrap_or(POINT_GAP_M), &mut ctx)).await?
        }
        Step::Recharge { to } => {
            let mut lease = LeaseKeeper::for_options(options);
            let mut patience = Patience::new(options.max_flight_polls, options.poll_interval);
            let mut charge = Trend::default();
            let last_cap = loop {
                if let Some((is_stop, reason)) = check_stop_or_combat_signal(options) {
                    if is_stop {
                        bail!("recharge stopped cleanly: {reason}");
                    }
                    let snap = read_safety_snapshot(client, &options.limits).await?;
                    return Err(handle_inflight_abort(
                        client,
                        &snap,
                        "aborted during recharge",
                        &[reason],
                        options,
                    )
                    .await);
                }
                lease.tick(client).await;
                let snap = read_safety_snapshot(client, &options.limits).await?;
                if let SafetyVerdict::Refuse(reasons) =
                    evaluate_inflight(&snap, baseline_hull_damage, &options.limits)
                {
                    return Err(
                        handle_inflight_abort(client, &snap, "aborted during recharge", &reasons, options)
                            .await,
                    );
                }
                if snap.capacitor >= *to {
                    return Ok(StepOutcome {
                        index: idx,
                        step: step.kind().into(),
                        status: "ok".into(),
                        detail: json!({"capacitor_mj": snap.capacitor, "target_mj": to}),
                    });
                }
                let full = charge.due(to - snap.capacitor, options.poll_interval);
                if !patience.wait(client, &[], full).await {
                    break snap.capacitor;
                }
            };
            bail!(
                "capacitor did not reach {to:.1} MJ before timeout (last reading {last_cap:.1} MJ)"
            );
        }
        Step::TakeNearby {
            object_type,
            count,
            radius,
        } => {
            let r = radius.unwrap_or(30_000.0);
            let limit = count.unwrap_or(1);
            let nearby = client
                .call("list_nearby", json!({"distance": r, "skip_category_ids": [2]}))
                .await?;
            let targets: Vec<String> = nearby["objects"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|o| {
                    o["type_name"]
                        .as_str()
                        .is_some_and(|n| n.eq_ignore_ascii_case(object_type))
                })
                .filter_map(|o| {
                    o["ball_id"]
                        .as_str()
                        .map(str::to_owned)
                        .or_else(|| o["ball_id"].as_u64().map(|n| n.to_string()))
                })
                .collect();
            if targets.is_empty() {
                bail!(
                    "no \"{object_type}\" found within {:.0} km",
                    r / 1000.0
                );
            }
            let mut ctx = ExecContext::new(baseline_hull_damage, options);
            let (mut taken, mut units, mut left) = (0usize, 0.0, None);
            for ball_id in &targets {
                if taken == limit || left.as_deref().is_some_and(is_full_hold_error) {
                    break;
                }
                let dist = client
                    .call("get_direction", json!({"ball_id": ball_id}))
                    .await
                    .ok()
                    .and_then(|d| d["distance"].as_f64())
                    .unwrap_or(0.0);
                if let Some(why) = on_heap(|| come_into_reach(client, ball_id, dist, &mut ctx)).await? {
                    left = Some(why);
                    continue;
                }
                let reeled = on_heap(|| reel_in(client, ball_id, object_type, &mut ctx)).await?;
                taken += usize::from(reeled.units > 0.0);
                units += reeled.units;
                left = reeled.left;
            }
            if let Some(why) = left.as_ref().filter(|_| taken == 0) {
                bail!("took no \"{object_type}\": {why}");
            }
            json!({"type": object_type, "taken": taken, "units": units, "left": left})
        }
        Step::LootNearby {
            object_type,
            radius,
            room,
        } => {
            let r = radius.unwrap_or(30_000.0);
            let min_room_m3 = room.unwrap_or(0.0);
            let nearby = client
                .call("list_nearby", json!({"distance": r, "skip_category_ids": [2]}))
                .await?;
            let targets = matching_loot_targets(&nearby, object_type.as_deref());
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            let (mut looted, mut left) = (0usize, None);
            for ball_id in &targets {
                let dist = client
                    .call("get_direction", json!({"ball_id": ball_id}))
                    .await
                    .ok()
                    .and_then(|d| d["distance"].as_f64())
                    .unwrap_or(0.0);
                if let Some(why) = on_heap(|| come_into_reach(client, ball_id, dist, &mut ctx)).await? {
                    left = Some(why);
                    continue;
                }
                if on_heap(|| crate::exec::dock::loot_with_room(client, ball_id, min_room_m3, &mut ctx)).await? {
                    looted += 1;
                }
            }
            json!({"type": object_type, "looted": looted, "left": left})
        }
        Step::Travel {
            target: None,
            point: None,
            ..
        } => bail!("travel step {idx} has neither target nor point"),
        Step::Shade { radius, clearance } => {
            let snap = read_safety_snapshot(client, &options.limits).await?;
            if snap.is_shaded(options.limits.sunlit_k) {
                json!({"already_shaded": true, "external_k": snap.external_k})
            } else {
                let occluder =
                    find_nearest_occluder(client, radius.unwrap_or(DEFAULT_SHADE_SEARCH_M)).await?;
                let geom = compute_anti_sun_shade_point(
                    client,
                    &occluder.ball_id,
                    clearance.unwrap_or(DEFAULT_SHADE_CLEARANCE_M),
                )
                .await?;
                let arrival = on_heap(|| fly_point_guarded(
                    client,
                    geom.shade_point,
                    POINT_GAP_M,
                    true,
                    baseline_hull_damage,
                    options,
                ))
                .await?;
                let shaded = arrival.is_shaded(options.limits.sunlit_k);
                if !shaded {
                    ensure_arrived(client).await?;
                }
                json!({
                    "occluder_ball_id": occluder.ball_id,
                    "occluder_type": occluder.type_name,
                    "shade_point": geom.shade_point,
                    "external_k": arrival.external_k,
                    "shaded": shaded,
                })
            }
        }
        Step::Wait { seconds } => {
            let total = Duration::from_secs_f64(seconds.max(0.0));
            let mut waited = Duration::ZERO;
            let step_chunk = options.poll_interval.max(Duration::from_millis(1));
            let mut lease = LeaseKeeper::for_options(options);
            while waited < total {
                if let Some((is_stop, reason)) = check_stop_or_combat_signal(options) {
                    if is_stop {
                        bail!("wait stopped cleanly: {reason}");
                    }
                    let snap = read_safety_snapshot(client, &options.limits).await?;
                    return Err(handle_inflight_abort(
                        client,
                        &snap,
                        "aborted during wait",
                        &[reason],
                        options,
                    )
                    .await);
                }
                waited += wait_for(client, &[], (total - waited).min(step_chunk)).await;
                lease.tick(client).await;
                let snap = read_safety_snapshot(client, &options.limits).await?;
                if let SafetyVerdict::Refuse(reasons) =
                    evaluate_inflight(&snap, baseline_hull_damage, &options.limits)
                {
                    return Err(
                        handle_inflight_abort(client, &snap, "aborted during wait", &reasons, options)
                            .await,
                    );
                }
            }
            json!({"waited_s": seconds})
        }
        Step::Use { item_type } => {
            let item_id = find_cargo_item(client, item_type)
                .await?
                .with_context(|| format!("no \"{item_type}\" found in cargo"))?;
            let result = client.call("use_item", json!({"item_id": item_id})).await?;
            json!({"type": item_type, "result": result})
        }
        Step::Refuel {
            amount,
            fuel_type,
            floor_kg,
            to_kg,
        } => {
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            on_heap(|| crate::exec::dock::execute_refuel(
                client,
                *amount,
                fuel_type.as_deref(),
                *floor_kg,
                *to_kg,
                &mut ctx,
            ))
            .await?
        }
        Step::SetModuleOnline { module, online } => {
            let mut ctx = ExecContext::new(baseline_hull_damage, options);
            on_heap(|| execute_set_module_online(client, module, *online, &mut ctx)).await?
        }
        Step::Dock { target, take, stay } => {
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            on_heap(|| crate::exec::dock::execute_dock(client, target, *take, *stay, &mut ctx)).await?
        }
        Step::Undock {} => {
            json!({"result": undock(client, options).await?})
        }
        Step::BoardShip { target } => {
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            on_heap(|| crate::exec::dock::execute_board_ship(client, target, &mut ctx)).await?
        }
        Step::SetAssemblyPower { target, on } => {
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            on_heap(|| crate::exec::dock::execute_set_assembly_power(client, target, *on, &mut ctx)).await?
        }
        Step::SetAssemblyModuleOnline {
            target,
            module,
            online,
        } => {
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            on_heap(|| crate::exec::dock::execute_set_assembly_module_online(
                client, target, module, *online, &mut ctx,
            ))
            .await?
        }
        Step::Install { module_type } => {
            let mut ctx = ExecContext::new(baseline_hull_damage, options);
            on_heap(|| execute_install(client, module_type, &mut ctx)).await?
        }
        Step::InstallExterior {
            module_type,
            facing,
        } => {
            let mut ctx = ExecContext::new(baseline_hull_damage, options);
            on_heap(|| execute_install_exterior(client, module_type, facing.as_deref(), &mut ctx)).await?
        }
        Step::Uninstall { module_type } => {
            let resolved = resolve_module(
                client,
                &crate::step::ModuleTarget::ByName(module_type.clone()),
            )
            .await?;
            let result = client
                .call("uninstall_module", json!({"module_id": resolved.module_id}))
                .await?;
            json!({"type": module_type, "result": result})
        }
        Step::Cast {
            gate_to,
            point,
            target_id,
            refuel,
        } => {
            on_heap(|| execute_cast(
                client,
                gate_to.as_deref(),
                *point,
                *target_id,
                *refuel == Some(true),
                baseline_hull_damage,
                options,
            ))
            .await?
        }
        Step::LaidCast { system, point, size_ls, along } => {
            let mut ctx = ExecContext::new(baseline_hull_damage, options);
            on_heap(|| execute_laid_cast(client, system.as_deref(), *point, *size_ls, along, &mut ctx)).await?
        }
        Step::Jump { gate_to, target } => {
            on_heap(|| execute_jump(
                client,
                gate_to.as_deref(),
                target.as_ref(),
                baseline_hull_damage,
                options,
            ))
            .await?
        }
        Step::Harvest {
            kind,
            target,
            stock,
            yields,
            max_cuts,
            cut_s,
            max_rock_s,
            search_range_m,
            require_clear_exit,
            ..
        } => {
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            let params = crate::exec::harvest::HarvestParams {
                kind,
                target: target.as_ref(),
                stock: *stock,
                yields,
                max_cuts: *max_cuts,
                cut_s: *cut_s,
                max_rock_s: *max_rock_s,
                search_range_m: *search_range_m,
                require_clear_exit: require_clear_exit.as_deref(),
            };
            on_heap(|| crate::exec::harvest::execute_harvest(client, &params, &mut ctx)).await?
        }
        Step::Craft {
            module,
            module_id,
            recipe_id,
            runs,
            keep,
            fit,
        } => {
            on_heap(|| execute_craft(
                client,
                module.as_ref(),
                *module_id,
                *recipe_id,
                *runs,
                keep,
                *fit,
                baseline_hull_damage,
                options,
            ))
            .await?
        }
        Step::FinishOrders { .. } => {
            let mut collected = Vec::new();
            for _ in 0..options.max_flight_polls {
                let snap = read_safety_snapshot(client, &options.limits).await?;
                if let SafetyVerdict::Refuse(reasons) =
                    evaluate_inflight(&snap, baseline_hull_damage, &options.limits)
                {
                    return Err(handle_inflight_abort(
                        client,
                        &snap,
                        "aborted during finish_orders",
                        &reasons,
                        options,
                    )
                    .await);
                }
                let ind = client.call("list_industry", json!({})).await?;
                let mut any_running = false;
                for m in ind["modules"].as_array().into_iter().flatten() {
                    let Some(mid) = m.get("module_id").filter(|v| !v.is_null()) else {
                        continue;
                    };
                    match m["job"]["state"].as_str() {
                        Some("ready") | Some("complete") | Some("done") => {
                            let res = client
                                .call("collect_output", json!({"module_id": mid}))
                                .await?;
                            collected.push(json!({"module_id": mid, "collected": res}));
                        }
                        Some("running") | Some("active") | Some("in_progress") => {
                            any_running = true;
                        }
                        _ => {}
                    }
                }
                if !any_running {
                    break;
                }
                client
                    .wait_event(
                        &["industry_job_ready"],
                        options.poll_interval.min(Duration::from_secs(30)),
                    )
                    .await?;
            }
            json!({"collected_count": collected.len(), "collected": collected})
        }
        Step::StaticCast { target } => {
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            on_heap(|| crate::exec::nav::execute_static_cast(client, target, &mut ctx)).await?
        }
        Step::ScoutSystem {
            expect_system,
            refuel,
        } => {
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            on_heap(|| crate::exec::nav::execute_scout_system(
                client,
                expect_system.as_deref(),
                *refuel == Some(true),
                &mut ctx,
            ))
            .await?
        }
        Step::Backtrack { distance, log_path } => {
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            on_heap(|| crate::exec::nav::execute_backtrack(
                client,
                *distance,
                log_path.as_deref(),
                &mut ctx,
            ))
            .await?
        }
        Step::GoHome {
            system_id,
            system_name,
            point,
            refuel,
            shade,
        } => {
            on_heap(|| execute_go_home(
                client,
                *system_id,
                system_name.as_deref(),
                *point,
                *refuel,
                *shade,
                baseline_hull_damage,
                options,
            ))
            .await?
        }
        Step::CrecheExit {} => {
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            on_heap(|| crate::exec::creche::execute_creche_exit(client, &mut ctx)).await?
        }
        Step::Extract {
            want,
            seconds,
            return_to,
            cast_to,
            cast_target_id,
            cast_away,
        } => {
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            on_heap(|| crate::exec::harvest::execute_extract(
                client,
                *want,
                *seconds,
                *return_to,
                *cast_to,
                *cast_target_id,
                *cast_away,
                &mut ctx,
            ))
            .await?
        }
        Step::WreckRound {
            lookouts,
            return_to,
            room,
            standoff_m,
            refuel,
            fuel_floor_kg,
            min_fd_per_min,
            cast_over_m,
            nearby_m,
            scanner_id,
            // The daemon flies the round again.
            repeat: _,
        } => {
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            let params = crate::exec::wreck::WreckRoundParams {
                lookouts,
                return_to: *return_to,
                room: *room,
                standoff_m: *standoff_m,
                refuel: *refuel,
                fuel_floor_kg: *fuel_floor_kg,
                min_fd_per_min: *min_fd_per_min,
                cast_over_m: *cast_over_m,
                nearby_m: *nearby_m,
                scanner_id: *scanner_id,
            };
            on_heap(|| crate::exec::wreck::execute_wreck_round(client, &params, &mut ctx)).await?
        }
        Step::KiteDrill {
            weapon,
            types,
            frail_only,
            target_ball_id,
            max_shots,
            max_kills,
            slug_speed_mps,
            leap_backoff,
            offline_after,
            abort_other_m,
            break_on_lock,
            hop_trigger_m,
            min_range_m,
            max_range_m,
        } => {
            use crate::exec::combat;
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            let frail_only = *frail_only == Some(true);
            let types = types.iter().filter(|kind| !frail_only || is_weak_raider(kind));
            combat::execute_kite_drill(
                client,
                &combat::KiteDrillParams {
                    weapon: weapon.as_deref().unwrap_or("Railgun"),
                    allowed_types: &types.cloned().collect::<Vec<_>>(),
                    target_ball_id: target_ball_id.as_deref(),
                    max_shots: max_shots.unwrap_or(5) as usize,
                    max_kills: *max_kills,
                    min_range_m: hop_trigger_m.or(*min_range_m).filter(|_| *leap_backoff != Some(false)),
                    max_range_m: max_range_m.unwrap_or(combat::DRILL_MAX_RANGE_M),
                    slug_speed_mps: slug_speed_mps.unwrap_or(combat::DEFAULT_SLUG_SPEED_MPS),
                    abort_other_m: *abort_other_m,
                    break_on_lock: *break_on_lock == Some(true),
                    offline_after: *offline_after,
                },
                &mut ctx,
            )
            .await?
        }
        Step::Call {
            command, arguments, ..
        } => {
            if crate::lint::is_forbidden_raw_command(command) {
                bail!("raw command `{command}` is unconditionally refused by gmind");
            }
            match client.call(command, arguments.clone()).await {
                Ok(result) => json!({"command": command, "result": result}),
                Err(err)
                    if command == "collect_output"
                        && is_no_active_job_error(&err.to_string()) =>
                {
                    json!({
                        "command": command,
                        "skipped": true,
                        "reason": err.to_string(),
                    })
                }
                Err(err) => return Err(err),
            }
        }
    };

    Ok(StepOutcome {
        index: idx,
        step: step.kind().into(),
        status: "ok".into(),
        detail,
    })
}

pub(crate) async fn fly_point_guarded(
    client: &mut impl GhostClient,
    point: [f64; 3],
    gap_m: f64,
    stop_when_shaded: bool,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<SafetySnapshot> {
    wait_for_flight_unsuppressed(client, options).await;
    let flight = json!({
        "ball_id": 0,
        "x": point[0],
        "y": point[1],
        "z": point[2],
        "distance": gap_m,
        "go_around": true,
    });
    order_flight(client, flight).await.context("fly_to point failed")?;
    let to = Destination::Point(point);
    monitor_guided_flight(client, to, gap_m, stop_when_shaded, baseline_hull_damage, options).await
}

/// Waits until the game gives the ship back (`suppressed`), which it does 6 s after a landing. Until
/// then it takes `fly_to` but ends the flight at once, and it refuses scans. Undocks a docked ship.
pub(crate) async fn wait_for_flight_unsuppressed(
    client: &mut impl GhostClient,
    options: &RunOptions,
) {
    let mut lease = LeaseKeeper::for_options(options);
    let mut patience = Patience::new(15, options.poll_interval);
    let look = SOON.min(options.poll_interval);
    let mut first = true;
    while let Ok(flight) = client.call("get_flight_input", json!({})).await
        && flight["suppressed"].as_bool() == Some(true)
    {
        if std::mem::take(&mut first) && docked(client).await {
            let _ = undock(client, options).await;
        } else if !patience.wait(client, &[], look).await {
            break;
        }
        lease.tick(client).await;
    }
}

/// Flies to `gap_m` from an object, most of a long way by Leap, and returns once the ship is there.
pub(crate) async fn fly_object_guarded(
    client: &mut impl GhostClient,
    ball_id: &str,
    gap_m: f64,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<SafetySnapshot> {
    let mut ctx = ExecContext::new(baseline_hull_damage, options);
    Box::pin(travel_near(client, ball_id, gap_m, &mut ctx)).await?;
    steer_to_object(client, ball_id, gap_m, baseline_hull_damage, options).await
}

/// Lets the game steer the ship to `gap_m` from an object, and returns once its flight is over.
pub(crate) async fn steer_to_object(
    client: &mut impl GhostClient,
    ball_id: &str,
    gap_m: f64,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<SafetySnapshot> {
    wait_for_flight_unsuppressed(client, options).await;
    for attempt in 0..3 {
        let flight = json!({"ball_id": ball_id, "distance": gap_m, "go_around": true});
        order_flight(client, flight).await.context("fly_to target failed")?;
        let to = Destination::Object(ball_id);
        let snap =
            monitor_guided_flight(client, to, gap_m, false, baseline_hull_damage, options).await?;
        let suppressed_abort = client
            .call("get_flight_input", json!({}))
            .await
            .ok()
            .is_some_and(|f| {
                f["suppressed"].as_bool() == Some(true)
                    || f["guided"]["last_end"]
                        .as_str()
                        .is_some_and(|s| s.contains("the game took the ship"))
            });
        if !suppressed_abort || attempt == 2 {
            return Ok(snap);
        }
        wait_for_flight_unsuppressed(client, options).await;
    }
    unreachable!("the third attempt returns")
}

#[derive(Clone, Copy)]
pub(crate) enum Destination<'a> {
    Point([f64; 3]),
    Object(&'a str),
}

/// A guided flight this close to its end is over. The last metres take the game several seconds more.
const ARRIVED_M: f64 = 5.0;

pub(crate) async fn monitor_guided_flight(
    client: &mut impl GhostClient,
    to: Destination<'_>,
    gap_m: f64,
    stop_when_shaded: bool,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<SafetySnapshot> {
    let mut lease = LeaseKeeper::for_options(options);
    let poll = options.poll_interval;
    let mut patience = Patience::new(options.max_flight_polls, poll);
    let tau_s = coast_tau_s(client).await;
    let mut wait = SOON.min(poll);
    loop {
        if let Some((is_stop, reason)) = check_stop_or_combat_signal(options) {
            let _ = client.call("stop", json!({})).await;
            if is_stop {
                bail!("guided flight stopped cleanly: {reason}");
            }
            let snap = read_safety_snapshot(client, &options.limits).await?;
            return Err(handle_inflight_abort(
                client,
                &snap,
                "aborted flight for combat signal",
                &[reason],
                options,
            )
            .await);
        }
        if !patience.wait(client, &["came_to_rest", "collision"], wait).await {
            let _ = client.call("stop", json!({})).await;
            return Err(NoWay("guided flight did not finish before safety poll timeout".into()).into());
        }
        lease.tick(client).await;
        let snap = read_safety_snapshot(client, &options.limits).await?;
        if let SafetyVerdict::Refuse(reasons) =
            evaluate_inflight(&snap, baseline_hull_damage, &options.limits)
        {
            return Err(
                handle_inflight_abort(client, &snap, "aborted flight for safety", &reasons, options)
                    .await,
            );
        }
        if stop_when_shaded && snap.is_shaded(options.limits.sunlit_k) {
            let _ = client.call("stop", json!({})).await;
            return Ok(snap);
        }
        let flight = client.call("get_flight_input", json!({})).await?;
        if flight["guided"]["flight"].is_null() {
            return Ok(snap);
        }
        let distance_m = match to {
            Destination::Point(point) => snap.position.map(|pos| norm(sub(point, pos))),
            Destination::Object(ball_id) => client
                .call("get_direction", json!({"ball_id": ball_id}))
                .await
                .ok()
                .and_then(|direction| direction["distance"].as_f64()),
        };
        wait = match distance_m {
            Some(distance_m) if distance_m <= gap_m + ARRIVED_M => return Ok(snap),
            Some(distance_m) => {
                arrival_due(distance_m - gap_m, ARRIVED_M, snap.speed, tau_s, poll)
            }
            None => poll,
        };
    }
}

fn matching_loot_targets(nearby: &Value, object_type: Option<&str>) -> Vec<String> {
    nearby["objects"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|o| {
            object_type.is_none_or(|want| {
                o["type_name"]
                    .as_str()
                    .is_some_and(|n| n.eq_ignore_ascii_case(want))
            })
        })
        .filter(|o| {
            o["group_name"].as_str() == Some("Spawn Container")
                || o["type_name"].as_str().is_some_and(|n| {
                    n.contains("Container")
                        || n.contains("Cache")
                        || n.contains("Locker")
                        || n.contains("Tank")
                })
        })
        .filter_map(|o| {
            o["ball_id"]
                .as_str()
                .map(str::to_owned)
                .or_else(|| o["ball_id"].as_u64().map(|n| n.to_string()))
        })
        .collect()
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

/// Maximum midpoint split depth for long in-system point hops with partial miss/break risk
/// (depth 1 => at most one midpoint split = 2 total legs; prevents runaway half-hop fuel burn).
const MAX_POINT_HOP_SPLIT_DEPTH: u8 = 1;
/// Maximum combined fuel (kg) allowed across a 2-leg split hop.
const MAX_SPLIT_TOTAL_FUEL_KG: f64 = 500.0;
/// Minimum fuel (kg) that must remain in the fuel bays after a 2-leg split hop for emergency escape.
const SPLIT_FUEL_RESERVE_KG: f64 = 200.0;
/// How far ahead to look for something in the way of a cast. Inside any system.
const NEARER_POINT_M: f64 = 15.0e9;
/// How long the ship turns for a Leap aside and for the cast after it.
const ASIDE_TURNS_S: f64 = 15.0;
/// How far beside a point the ship lands when it cannot cast to the point itself. The rest takes a Leap.
const LANDS_BESIDE_M: [f64; 2] = [20_000.0, LONGEST_LOOK_M];
/// Error of a cast that something beside the ship would break.
pub(crate) const CAST_WAY_BLOCKED: &str = "the way of the cast is blocked";
/// Error of a cast that would break farther on, at the end of its way.
const CAST_UNREACHABLE: &str = "cast destination unreachable";
/// Error of a cast that ended at someone else's Locus, which may be a trap.
pub(crate) const CAUGHT_BY_OTHERS: &str = "caught by a Locus that is not ours";

pub(crate) async fn execute_cast(
    client: &mut impl GhostClient,
    gate_to: Option<&str>,
    point: Option<[f64; 3]>,
    target_id: Option<u64>,
    do_refuel: bool,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<Value> {
    let mut ctx = ExecContext::new(baseline_hull_damage, options);
    // The places from which the ship flew aside, and the one in open space to which it cast.
    let mut left = Vec::new();
    let mut via = None;
    loop {
        let cast = on_heap(|| execute_cast_depth(
            client,
            gate_to,
            point,
            target_id,
            do_refuel,
            baseline_hull_damage,
            options,
            0,
        ));
        let err = match (cast.await, via) {
            (Err(err), None) => err,
            (Ok(mut cast), Some(via)) => {
                cast["legs"] = json!(cast["legs"].as_u64().unwrap_or(1) + 1);
                cast["via"] = json!(via);
                return Ok(cast);
            }
            (done, _) => return done,
        };
        let (what, is_blocked_here) = (err.to_string(), err.to_string().contains(CAST_WAY_BLOCKED));
        if !is_blocked_here && !what.contains(CAST_UNREACHABLE) {
            return Err(err);
        }
        let snap = read_safety_snapshot(client, &options.limits).await?;
        let (world, chain) = evaluate_guard_chain(client, &snap, baseline_hull_damage, None, options).await;
        if world.ship_params.has_online_leap
            && let Some(to) = point
            && let Some(place) = place_beside(client, &snap, to, options).await
        {
            return on_heap(|| land_beside(client, place, to, &mut ctx)).await;
        }
        if !is_blocked_here {
            return Err(err);
        }
        via = on_heap(|| go_round(client, point, &snap, &world, &chain, &mut left, &mut ctx)).await?;
    }
}

/// A place beside `to` that a cast from here reaches although one to `to` itself would break: what is in the way of
/// that lies on its line, most often close to one of its ends.
async fn place_beside(
    client: &mut impl GhostClient,
    from: &SafetySnapshot,
    to: Vec3,
    options: &RunOptions,
) -> Option<Vec3> {
    let here = from.position?;
    let way = sub(to, here);
    let line = normalize(way)?;
    let up = square_to(line)?;
    let right = cross(line, up);
    for out_m in LANDS_BESIDE_M.into_iter().filter(|out_m| 2.0 * out_m < norm(way)) {
        for side in [up, right, scale(up, -1.0), scale(right, -1.0)] {
            let place = add(to, scale(side, out_m));
            if options.check_destination(from.solar_system_id, place).is_ok()
                && would_break(client, here, place).await == Some(false)
            {
                return Some(place);
            }
        }
    }
    None
}

/// Casts to a `place` beside the point `to` and flies the rest.
async fn land_beside(
    client: &mut impl GhostClient,
    place: Vec3,
    to: Vec3,
    ctx: &mut ExecContext<'_>,
) -> Result<Value> {
    if let Some(ref sink) = ctx.options.log {
        sink.write("decision", "cast_way_blocked", json!({"via": place, "by": "landing"}));
    }
    let (hull_damage, options) = (ctx.baseline_hull_damage, ctx.options);
    let depth = MAX_POINT_HOP_SPLIT_DEPTH;
    let cast = on_heap(|| execute_cast_depth(client, None, Some(place), None, false, hull_damage, options, depth));
    let mut cast = cast.await?;
    cast["flown"] = travel_point_multihop(client, to, HOP_MIN_M / 2.0, ctx).await?;
    Ok(cast)
}

/// What a cast step returns when the ship is nearer to the target than the shortest hop. A step finds
/// that when it runs again after its cast landed while the client had lost the server.
fn already_there(label: &str, left_m: f64, options: &RunOptions) -> Option<Value> {
    if left_m >= HOP_MIN_M {
        return None;
    }
    let there = json!({"destination": label, "already_there": true, "distance_m": left_m, "legs": 0});
    if let Some(ref sink) = options.log {
        sink.write("decision", "cast_already_there", there.clone());
    }
    Some(there)
}

/// Flies to a point that is too near for a cast, which takes about 160 kg of fuel at any distance.
pub(crate) async fn fly_instead_of_cast(
    client: &mut impl GhostClient,
    point: [f64; 3],
    distance_m: f64,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<Value> {
    if let Some(ref sink) = options.log {
        let why = json!({"distance_m": distance_m.round(), "cast_from_m": MULTIHOP_LEAP_MIN_M});
        sink.write("decision", "cast_too_short", why);
    }
    let mut ctx = ExecContext::new(baseline_hull_damage, options);
    // Near enough that the same step finds itself there when it runs again.
    let flown = travel_point_multihop(client, point, HOP_MIN_M / 2.0, &mut ctx).await?;
    Ok(json!({"destination": "point", "flown": flown, "legs": 0}))
}

#[allow(clippy::too_many_arguments)]
async fn execute_cast_depth(
    client: &mut impl GhostClient,
    gate_to: Option<&str>,
    point: Option<[f64; 3]>,
    target_id: Option<u64>,
    do_refuel: bool,
    baseline_hull_damage: f64,
    options: &RunOptions,
    split_depth: u8,
) -> Result<Value> {
    let snap = read_safety_snapshot(client, &options.limits).await?;
    let here = snap.position.unwrap_or([0.0; 3]);
    let (plot_args, quote_args, dest_pos, hop_dist, label) = if let Some(g) = gate_to {
        let gate = resolve_stargate(client, g).await?;
        let tid = gate
            .target_id
            .with_context(|| format!("Stargate to \"{g}\" has no cast target_id"))?;
        (
            json!({"target_id": tid, "align": true}),
            json!({"target_id": tid}),
            None,
            0.0,
            format!("gate_to:{g}"),
        )
    } else if let Some(p) = point {
        let dist = norm(sub(p, here));
        if let Some(there) = already_there("point", dist, options) {
            return Ok(there);
        }
        options.check_destination(snap.solar_system_id, p)?;
        if dist < MULTIHOP_LEAP_MIN_M {
            return on_heap(|| fly_instead_of_cast(client, p, dist, baseline_hull_damage, options)).await;
        }
        (
            json!({"target_id": 0, "x": p[0], "y": p[1], "z": p[2], "distance": dist, "align": true}),
            json!({"target_id": 0, "x": p[0], "y": p[1], "z": p[2], "distance": dist}),
            Some(p),
            dist,
            "point".to_owned(),
        )
    } else if let Some(tid) = target_id {
        (
            json!({"target_id": tid, "align": true}),
            json!({"target_id": tid}),
            None,
            0.0,
            format!("target_id:{tid}"),
        )
    } else {
        bail!("cast requires gate_to, point, or target_id");
    };

    if do_refuel {
        let _ = crate::exec::dock::refuel_bays_from_cargo(client, None, None, None, None, options)
            .await?;
    }

    let mut quote = Value::Null;
    let mut parsed_arrival = 1.0_f64;
    let mut parsed_fuel_kg: Option<f64> = None;
    let mut quote_ready = false;
    let mut lease = LeaseKeeper::for_options(options);
    for attempt in 0..12 {
        lease.tick(client).await;
        quote = client.call("get_cast_quote", quote_args.clone()).await?;
        let parsed = parse_cast_quote(&quote).context("malformed get_cast_quote reply")?;
        let quoted_m = quote["distance"].as_f64();
        if let Some(there) = quoted_m.and_then(|left_m| already_there(&label, left_m, options)) {
            return Ok(there);
        }
        let distance_m = quoted_m.unwrap_or(hop_dist);
        let breaks_in_reach =
            parsed.may_break() && parsed.min_reach_m.is_none_or(|reach| distance_m < reach);
        if breaks_in_reach {
            // Something is on this line, and a stop half way would be on it as well.
            let is_blocked_here = way_is_blocked(client, here, dest_pos).await;
            let why = if is_blocked_here { CAST_WAY_BLOCKED } else { CAST_UNREACHABLE };
            bail!(NoWay(format!("{why} for {label}: arrival {:.2}", parsed.arrival)));
        }
        let verdict = if dest_pos.is_some() {
            evaluate_hop_quote(&parsed, 0.95, false)
        } else {
            evaluate_cast_quote(&parsed, 0.95)
        };
        match verdict {
            CastQuoteVerdict::Ready => {
                parsed_arrival = parsed.arrival;
                parsed_fuel_kg = parsed.fuel_kg;
                quote_ready = true;
                break;
            }
            CastQuoteVerdict::WaitSettle { seconds }
            | CastQuoteVerdict::WaitCooldown { seconds }
                if attempt < 11 =>
            {
                let wait_total = if options.poll_interval.is_zero() {
                    Duration::ZERO
                } else {
                    Duration::from_secs_f64(seconds.clamp(0.1, 60.0))
                };
                let slice =
                    options
                        .poll_interval
                        .clamp(Duration::from_millis(1), Duration::from_secs(2));
                let mut waited = Duration::ZERO;
                while waited < wait_total {
                    if let Some((is_stop, reason)) = check_stop_or_combat_signal(options) {
                        if is_stop {
                            bail!("cast cooldown wait stopped cleanly: {reason}");
                        }
                        let cur = read_safety_snapshot(client, &options.limits).await?;
                        return Err(handle_inflight_abort(
                            client,
                            &cur,
                            "aborted during cast cooldown wait",
                            &[reason],
                            options,
                        )
                        .await);
                    }
                    waited += wait_for(client, &[], (wait_total - waited).min(slice)).await;
                    lease.tick(client).await;
                    let cur = read_safety_snapshot(client, &options.limits).await?;
                    if let SafetyVerdict::Refuse(reasons) =
                        evaluate_inflight(&cur, baseline_hull_damage, &options.limits)
                    {
                        return Err(handle_inflight_abort(
                            client,
                            &cur,
                            "aborted during cast cooldown wait for safety",
                            &reasons,
                            options,
                        )
                        .await);
                    }
                }
            }
            CastQuoteVerdict::LowArrivalRisk { .. }
            | CastQuoteVerdict::MissRisk { caustics: false, .. }
                if dest_pos.is_some() && split_depth < MAX_POINT_HOP_SPLIT_DEPTH =>
            {
                let p = dest_pos.expect("checked is_some");
                let mid = [
                    (here[0] + p[0]) * 0.5,
                    (here[1] + p[1]) * 0.5,
                    (here[2] + p[2]) * 0.5,
                ];
                let mid_dist = norm(sub(mid, here));
                let mid_quote = client
                    .call(
                        "get_cast_quote",
                        json!({"target_id": 0, "x": mid[0], "y": mid[1], "z": mid[2], "distance": mid_dist}),
                    )
                    .await?;
                let mid_parsed =
                    parse_cast_quote(&mid_quote).context("malformed midpoint get_cast_quote reply")?;
                let orig_risk = parsed
                    .break_chance
                    .or(parsed.miss_chance)
                    .unwrap_or((1.0 - parsed.arrival).max(0.0));
                let mid_risk = mid_parsed
                    .break_chance
                    .or(mid_parsed.miss_chance)
                    .unwrap_or((1.0 - mid_parsed.arrival).max(0.0));
                if evaluate_hop_quote(&mid_parsed, 0.95, false) != CastQuoteVerdict::Ready
                    || mid_risk >= orig_risk - 0.05
                {
                    bail!(
                        "cast split refused for {label}: midpoint did not cleanly lower break/miss risk (full={:.1}%, mid={:.1}%)",
                        orig_risk * 100.0,
                        mid_risk * 100.0,
                    );
                }
                let leg_fuel_kg = mid_parsed.fuel_kg.or(parsed.fuel_kg).unwrap_or(0.0);
                let held_fuel_kg = mid_parsed.fuel_held_kg.or(parsed.fuel_held_kg).or(snap.fuel);
                ensure_fuel_for_two_legs(&label, leg_fuel_kg, held_fuel_kg)?;

                let leg1 = on_heap(|| execute_cast_depth(
                    client,
                    None,
                    Some(mid),
                    None,
                    false,
                    baseline_hull_damage,
                    options,
                    split_depth + 1,
                ))
                .await?;
                let leg2 = on_heap(|| execute_cast_depth(
                    client,
                    None,
                    Some(p),
                    None,
                    do_refuel,
                    baseline_hull_damage,
                    options,
                    split_depth + 1,
                ))
                .await
                .map_err(|e| {
                    anyhow::anyhow!("{CAST_UNREACHABLE} after midpoint split for {label}: {e:#}")
                })?;
                let legs = leg1["legs"].as_u64().unwrap_or(1) + leg2["legs"].as_u64().unwrap_or(1);
                return Ok(json!({
                    "destination": label,
                    "arrival": leg2["arrival"],
                    "landing_spread_m": leg2["landing_spread_m"],
                    "split": true,
                    "legs": legs,
                }));
            }
            other => {
                bail!("cast quote refused for {label}: {other:?}");
            }
        }
    }
    if !quote_ready {
        bail!(
            "cast quote remained unready after cooldown retries for {label}: castable={}, arrival={:.2}",
            quote["castable"],
            quote["arrival"].as_f64().unwrap_or(0.0)
        );
    }
    let arrival = parsed_arrival;
    let spread = quote["landing_spread"].as_f64().unwrap_or(0.0);
    let dest_k = quote["external_k"].as_f64().unwrap_or(snap.external_k);

    // Bingo fuel check: before committing any non-home outbound cast, verify bays + cargo D-Fuel
    // + producible D-Fuel can cover this cast plus trip home from the landing point plus one
    // escape-cast reserve. Never blocks `go_home`, the automatic `bingo-home` mission, or direct
    // casts to home.
    let casting_to_home = options.exempt_from_bingo
        || options
            .fuel_policy
            .is_at_home_point(snap.solar_system_id, dest_pos);
    if options.fuel_policy.bingo_enforced() && !casting_to_home {
        let live_per_cast = parsed_fuel_kg
            .filter(|&k| k > 10.0)
            .unwrap_or_else(|| options.fuel_policy.effective_per_cast_kg());
        let this_cast_kg = parsed_fuel_kg.unwrap_or(live_per_cast);
        let return_casts = options.fuel_policy.estimate_return_casts(
            snap.solar_system_id,
            dest_pos.or(snap.position),
            gate_to.is_some(),
        );
        let cur_snap = read_safety_snapshot(client, &options.limits).await.unwrap_or_else(|_| snap.clone());
        let held_kg = cur_snap.fuel.or(quote["fuel_held_kg"].as_f64());
        ensure_fuel_for_return(client, &label, this_cast_kg, live_per_cast, return_casts, held_kg, options)
            .await?;
    }

    let salves = count_cargo_qty(client, "Thermal Salve")
        .await
        .unwrap_or(0.0)
        .max(0.0) as u32;
    ensure_certified(
        "cast",
        snap.certify_cast(dest_pos, spread, dest_k, salves, &options.avoid_zones),
    )?;

    let prior_arrival = match align_cast_plot(
        client,
        &plot_args,
        &label,
        true,
        baseline_hull_damage,
        options,
    )
    .await?
    {
        CastAlignOutcome::Aligned { prior_arrival } => prior_arrival,
        CastAlignOutcome::Stopped(reason) => {
            let _ = client.call("cast_abort", json!({})).await;
            let _ = client.call("stop", json!({})).await;
            bail!("cast stopped cleanly before commit: {reason}");
        }
        CastAlignOutcome::Preempted { context, reasons } => {
            let _ = client.call("cast_abort", json!({})).await;
            let cur = read_safety_snapshot(client, &options.limits).await?;
            return Err(handle_inflight_abort(client, &cur, &context, &reasons, options).await);
        }
        CastAlignOutcome::Blocked => bail!(NoWay(format!("{CAST_WAY_BLOCKED} for {label}"))),
    };

    let pre_commit = read_safety_snapshot(client, &options.limits).await?;
    ensure_certified(
        "cast_commit",
        pre_commit.certify_cast(dest_pos, spread, dest_k, salves, &options.avoid_zones),
    )?;

    let planned_distance_m = if hop_dist > 0.0 {
        Some(hop_dist)
    } else {
        plot_args["distance"].as_f64().filter(|&d| d > 0.0)
    };
    let cast_target_id = plot_args["target_id"]
        .as_u64()
        .filter(|&id| id > 0)
        .or(target_id);
    commit_and_land_cast(
        client,
        &label,
        prior_arrival.as_ref(),
        planned_distance_m,
        cast_target_id,
        options,
    )
    .await?;

    Ok(json!({
        "destination": label,
        "arrival": arrival,
        "landing_spread_m": spread,
        "legs": 1,
    }))
}

/// Refuses a cast that would leave less fuel aboard than the `return_casts` home take and an escape cast.
pub(crate) async fn ensure_fuel_for_return(
    client: &mut impl GhostClient,
    label: &str,
    this_cast_kg: f64,
    per_cast_kg: f64,
    return_casts: u32,
    held_kg: Option<f64>,
    options: &RunOptions,
) -> Result<()> {
    if !options.fuel_policy.bingo_enforced() {
        return Ok(());
    }
    let cargo = client.call("list_cargo", json!({})).await.ok();
    let reserve_kg = options.fuel_policy.effective_escape_reserve_kg();
    let headroom =
        compute_fuel_headroom(held_kg.unwrap_or(0.0), cargo.as_ref(), per_cast_kg, return_casts, reserve_kg);
    let Err(reason) = check_bingo_fuel_for_cast(&headroom, this_cast_kg, label) else {
        return Ok(());
    };
    if let Some(ref sink) = options.log {
        sink.write(
            "decision",
            "bingo_fuel",
            json!({
                "destination": label,
                "this_cast_kg": this_cast_kg,
                "post_cast_total_kg": (headroom.total_fuel_kg - this_cast_kg).max(0.0),
                "headroom": headroom,
                "reason": reason,
            }),
        );
    }
    bail!("{reason}")
}

/// Keeps two casts in place of one from draining the bays below what an escape takes.
fn ensure_fuel_for_two_legs(label: &str, leg_kg: f64, held_kg: Option<f64>) -> Result<()> {
    let total_kg = leg_kg * 2.0;
    if total_kg > MAX_SPLIT_TOTAL_FUEL_KG {
        bail!(
            "cast split refused for {label}: 2-leg fuel cost {total_kg:.0} kg exceeds {MAX_SPLIT_TOTAL_FUEL_KG:.0} kg split budget"
        );
    }
    if let Some(held_kg) = held_kg
        && total_kg > 0.0
        && held_kg - total_kg < SPLIT_FUEL_RESERVE_KG
    {
        bail!(
            "cast split refused for {label}: 2-leg fuel cost {total_kg:.0} kg would leave {:.0} kg (< {SPLIT_FUEL_RESERVE_KG:.0} kg escape reserve)",
            (held_kg - total_kg).max(0.0)
        );
    }
    Ok(())
}

/// Whether something right beside the ship is in the way of a cast that would break, such as the rock it
/// hides behind. Then a cast to a nearer point in the same direction would break as well, which it would
/// not when the destination itself is forbidden. Sites and gates (no `to`) never are.
async fn way_is_blocked(
    client: &mut impl GhostClient,
    here: [f64; 3],
    to: Option<[f64; 3]>,
) -> bool {
    let Some(to) = to else {
        return true;
    };
    let way = sub(to, here);
    let distance = norm(way);
    let nearer_m = (distance * 0.5).min(NEARER_POINT_M);
    let nearer = add(here, scale(way, nearer_m / distance.max(1.0)));
    would_break(client, here, nearer).await == Some(true)
}

/// Whether a cast from `here` to `place` would probably break, when the game quotes one.
async fn would_break(client: &mut impl GhostClient, here: Vec3, place: Vec3) -> Option<bool> {
    let args = json!({
        "target_id": 0, "x": place[0], "y": place[1], "z": place[2], "distance": norm(sub(place, here)),
    });
    let quote = client.call("get_cast_quote", args).await.unwrap_or_default();
    parse_cast_quote(&quote).map(|quote| quote.may_break())
}

/// Goes to where nothing may be in the way of a cast to `to`. Which ways are clear is known only from quotes: the
/// game does not list everything that can block one. The ship flies aside by Leap, or it casts to open space, which
/// takes the fuel of one more cast. Returns where such a cast went.
async fn go_round(
    client: &mut impl GhostClient,
    to: Option<Vec3>,
    snap: &SafetySnapshot,
    world: &WorldState,
    chain: &ChainState,
    left: &mut Vec<Vec3>,
    ctx: &mut ExecContext<'_>,
) -> Result<Option<Vec3>> {
    let options = ctx.options;
    if left.len() < FLIGHTS_ASIDE && chain.is_closed() && can_leap_aside(world, &options.limits) {
        let line = to.zip(snap.position).and_then(|(to, here)| normalize(sub(to, here)));
        return match fly_aside(client, snap, line, left, ctx).await {
            Err(err) if !err.is::<NoWay>() => Err(err),
            _ => Ok(None),
        };
    }
    let going_home =
        options.exempt_from_bingo || options.fuel_policy.is_at_home_point(snap.solar_system_id, to);
    if !going_home {
        let per_cast_kg = options.fuel_policy.effective_per_cast_kg();
        ensure_fuel_for_two_legs("a blocked way", per_cast_kg, snap.fuel)
            .map_err(|refused| NoWay(format!("{CAST_WAY_BLOCKED}: {refused}")))?;
    }
    let via = cast_to_cold_space(client, world, options)
        .await
        .with_context(|| format!("{CAST_WAY_BLOCKED}, and open space is out of reach"))?;
    if let Some(ref sink) = options.log {
        sink.write("decision", "cast_way_blocked", json!({"via": via, "by": "cast"}));
    }
    Ok(Some(via))
}

/// Whether the ship can fly aside by Leap and turn for its cast before the sun makes it so hot that it has to break
/// off.
fn can_leap_aside(world: &WorldState, limits: &SafetyLimits) -> bool {
    let leap = simulate_leap_leg(&world.ship_params, LONGEST_LOOK_M, 0.0, 0.0, false);
    let outside_k = world.sunlit_external_k + SafetyCalibration::default().leap_heat_offset_k;
    let takes_s = leap.total_flight_s + ASIDE_TURNS_S;
    let hottest_k = predict_temp_after(world.internal_k, outside_k, takes_s, world.tau_heat_s);
    world.ship_params.has_online_leap && hottest_k < world.overheat_at_k - limits.overheat_margin_k
}

enum CastAlignOutcome {
    Aligned { prior_arrival: Option<Value> },
    /// The latest quote says that the cast would break.
    Blocked,
    Stopped(String),
    Preempted { context: String, reasons: Vec<String> },
}

/// What a plotted cast that cannot be committed yet waits for.
fn awaited(status: &CastStatus) -> String {
    let left_s = status.phase_left_s.unwrap_or(0.0);
    match (status.off_rad, status.phase_name.as_deref()) {
        (_, phase) if status.under_way() => {
            format!("another cast to end ({}, {left_s:.1} s left)", phase.unwrap_or("charging"))
        }
        (Some(off), _) => format!("the ship to turn ({off:.3} rad off)"),
        (None, _) => "a plot that lines up".into(),
    }
}

/// Plots a cast and waits for alignment (`plot.aligned == true`) while beating `LeaseHeartbeat`,
/// re-plotting once on turn stall, failing fast on `held_still` (Mass Displacement Shield), and
/// enforcing a hard alignment timeout so a cast never hangs.
async fn align_cast_plot(
    client: &mut impl GhostClient,
    plot_args: &Value,
    label: &str,
    check_inflight: bool,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<CastAlignOutcome> {
    let mut lease = LeaseKeeper::for_options(options);
    lease.tick(client).await;
    let plot_res = match client.call("cast_plot", plot_args.clone()).await {
        Ok(v) => v,
        Err(err) => {
            let text = format!("{err:#}");
            let low = text.to_ascii_lowercase();
            if low.contains("held_still")
                || low.contains("displacement shield")
                || low.contains("not_held_still")
            {
                bail!(
                    "cast_plot refused for {label}: held_still (active Mass Displacement Shield): {text}"
                );
            }
            return Err(err);
        }
    };
    if plot_res["shielded"] == true {
        bail!("cast_plot refused for {label}: held_still (active Mass Displacement Shield)");
    }

    let poll_wait = options.poll_interval.min(Duration::from_secs(2));
    let mut patience = Patience::new(options.max_flight_polls.clamp(1, 60), poll_wait);
    let mut stall = Patience::new(STALLED_ALIGN_POLLS, poll_wait);
    let align_started = Instant::now();
    let mut best_off = f64::INFINITY;
    let mut turn = Trend::default();
    let mut last_turn_progress = Instant::now();
    let mut replotted = false;
    let mut waited_for = "a readable cast status".to_owned();

    loop {
        let mut wait = poll_wait;
        if check_inflight && let Some((is_stop, reason)) = check_stop_or_combat_signal(options) {
            if is_stop {
                return Ok(CastAlignOutcome::Stopped(reason));
            }
            return Ok(CastAlignOutcome::Preempted {
                context: "cast aborted before commit by Pipe 1 combat signal".into(),
                reasons: vec![reason],
            });
        }
        lease.tick(client).await;

        let st = client.call("get_cast_status", json!({})).await?;
        let Some(parsed) = parse_cast_status(&st) else {
            if patience.wait(client, &[], wait).await {
                continue;
            }
            break;
        };
        if parsed.shielded {
            let _ = client.call("cast_abort", json!({})).await;
            bail!(
                "cast aborted while aligning for {label}: held_still (active Mass Displacement Shield)"
            );
        }
        waited_for = awaited(&parsed);
        match next_cast_action(&parsed, false, None) {
            CastProgress::Stopped => bail!("cast aborted while aligning for {label}"),
            CastProgress::ReadyToCommit => {
                // The status quotes the cast afresh from where the ship is now.
                if parse_cast_quote(&st["plot"]["quote"]).is_some_and(|quote| quote.may_break()) {
                    let _ = client.call("cast_abort", json!({})).await;
                    return Ok(CastAlignOutcome::Blocked);
                }
                let prior_arrival = st.get("arrival").filter(|a| !a.is_null()).cloned();
                return Ok(CastAlignOutcome::Aligned { prior_arrival });
            }
            CastProgress::NeedPlot => {
                if !replotted {
                    replotted = true;
                    let _ = client.call("cast_plot", plot_args.clone()).await;
                } else {
                    break;
                }
            }
            _ => {
                if align_started.elapsed() >= CAST_ALIGN_TIMEOUT {
                    break;
                }
                if let (Some(off), Some(circle)) = (parsed.off_rad, parsed.circle_rad) {
                    wait = turn.due(off - circle, poll_wait);
                }
                let mut made_turn_progress = false;
                if let Some(off) = parsed.off_rad {
                    if off < best_off - 0.01 {
                        best_off = off;
                        last_turn_progress = Instant::now();
                        made_turn_progress = true;
                    } else if !replotted && last_turn_progress.elapsed() >= CAST_TURN_STALL_TIMEOUT
                    {
                        replotted = true;
                        last_turn_progress = Instant::now();
                        let _ = client.call("cast_plot", plot_args.clone()).await;
                    }
                }
                // Build 3871971: `aligning` is false both when nothing turns (stalled) and when
                // self-turning Emitters slew on their own (`off_rad` still decreasing). Abort fast
                // only when `aligning == false` AND `off_rad` is not improving.
                if parsed.aligning == Some(false) && !made_turn_progress {
                    let hopeless = !stall.lasts(wait);
                    if !replotted {
                        replotted = true;
                        last_turn_progress = Instant::now();
                        let _ = client.call("cast_plot", plot_args.clone()).await;
                    } else if hopeless {
                        let _ = client.call("cast_abort", json!({})).await;
                        bail!(
                            "cast plot is not aligning for {label} (plot.aligning=false and stalled)"
                        );
                    }
                } else {
                    stall = Patience::new(STALLED_ALIGN_POLLS, poll_wait);
                }
            }
        }

        if !patience.wait(client, &[], wait).await {
            break;
        }
        lease.tick(client).await;

        if check_inflight {
            let cur = read_safety_snapshot(client, &options.limits).await?;
            if let SafetyVerdict::Refuse(reasons) =
                evaluate_inflight(&cur, baseline_hull_damage, &options.limits)
            {
                return Ok(CastAlignOutcome::Preempted {
                    context: "cast aborted before commit for safety".into(),
                    reasons,
                });
            }
        }
    }

    let _ = client.call("cast_abort", json!({})).await;
    bail!(
        "cast not ready to commit after {}s for {label}: waited for {waited_for}",
        align_started.elapsed().as_secs()
    );
}

/// Why a landed cast failed, if it did. A cast that our own Locus caught, or the gate it went to, arrived.
/// The game does not tell whose Locus it was, but it sets the ship down in front of it, so what caught the
/// cast is the nearest ship or gate.
pub(crate) async fn landing_failure(client: &mut impl GhostClient, landed: &CastStatus) -> Option<String> {
    let reason = cast_arrival_failure_reason(landed)?;
    if !landed.caught() {
        return Some(reason);
    }
    // Celestials, which gates are, and ships.
    let query = json!({"distance": 300_000.0, "category_ids": [2, 6]});
    let nearby = client.call("list_nearby", query).await.unwrap_or_default();
    let mut objects = nearby["objects"].as_array().into_iter().flatten();
    let catcher = objects.find(|o| o["category_name"] == "Ship" || o["group_name"] == "Stargate");
    let ours = match catcher {
        Some(gate) if gate["group_name"] == "Stargate" => true,
        Some(ship) => {
            let ours = own_objects(client).await.unwrap_or_default();
            parse_id_string(&ship["ball_id"]).is_some_and(|id| ours.contains(&id))
        }
        None => false,
    };
    (!ours).then(|| format!("{CAUGHT_BY_OTHERS}: {reason}"))
}

/// Commits an aligned cast once (honoring `pending: true` without double-committing) and waits
/// for landing while beating `LeaseHeartbeat` on every poll, failing when the cast broke or someone
/// else's Locus caught it, enforcing charge-start and landing timeouts, and recording
/// `decision/cast_completed` with distance in metres, light-seconds, and light-years.
async fn commit_and_land_cast(
    client: &mut impl GhostClient,
    label: &str,
    prior_arrival: Option<&Value>,
    planned_distance_m: Option<f64>,
    target_id: Option<u64>,
    options: &RunOptions,
) -> Result<()> {
    let mut lease = LeaseKeeper::for_options(options);
    lease.tick(client).await;

    let (origin_pos, origin_sys) = if options.log.is_some() {
        match client.call("get_ship_state", json!({})).await {
            Ok(st) => (parse_vec3(&st["position"]), st["solar_system_id"].as_u64()),
            Err(_) => (None, None),
        }
    } else {
        (None, None)
    };

    let commit_res = client.call("cast_commit", json!({})).await?;
    let commit_pending = commit_res["pending"] == true;
    let poll_wait = options.poll_interval.min(Duration::from_secs(2));
    let commit_started = Instant::now();
    let mut patience = Patience::new(options.max_flight_polls.clamp(1, 150), poll_wait);
    let mut saw_active_charge = false;
    let mut cleared_without_arrival_polls = 0u32;

    while patience.wait(client, &["cast_arrived"], poll_wait).await {
        lease.tick(client).await;

        let st = client.call("get_cast_status", json!({})).await?;
        let Some(parsed) = parse_cast_status(&st) else {
            continue;
        };
        let arrival_is_fresh = parsed.arrival_present
            && (prior_arrival.is_none() || st.get("arrival") != prior_arrival);
        let has_arrival = arrival_is_fresh || (parsed.arrival_present && saw_active_charge);
        let prior_outcome = prior_arrival
            .and_then(|a| a.get("outcome"))
            .and_then(Value::as_str);

        match next_cast_action(&parsed, commit_pending, prior_outcome) {
            CastProgress::Stopped => bail!("cast charge stopped before landing for {label}"),
            CastProgress::WaitTransit if parsed.under_way() => {
                saw_active_charge = true;
                cleared_without_arrival_polls = 0;
                continue;
            }
            CastProgress::Landed { .. } => {
                surroundings_listed(client, options).await;
                if let Some(reason) = landing_failure(client, &parsed).await {
                    bail!("cast landing failed for {label}: {reason}");
                }
                emit_cast_completed_decision(
                    client,
                    label,
                    origin_pos,
                    origin_sys,
                    planned_distance_m,
                    target_id,
                    parsed.arrival_outcome.as_deref().unwrap_or("arrived"),
                    options,
                )
                .await;
                return Ok(());
            }
            _ => {}
        }

        // On live Stillness, `plotted == false && charging == false` can appear ~1.5 s before
        // `arrival` and destination grid objects load; when we observed charging, wait for
        // `arrival` (with a 3-poll grace fallback so synthetic mocks never hang).
        let landed_by_clear = if !parsed.plotted && !parsed.charging && !parsed.committed {
            if has_arrival || !saw_active_charge {
                !commit_pending || has_arrival
            } else {
                cleared_without_arrival_polls += 1;
                cleared_without_arrival_polls >= 3
            }
        } else {
            false
        };
        if landed_by_clear {
            surroundings_listed(client, options).await;
            if (arrival_is_fresh || saw_active_charge)
                && let Some(reason) = landing_failure(client, &parsed).await
            {
                bail!("cast landing failed for {label}: {reason}");
            }
            emit_cast_completed_decision(
                client,
                label,
                origin_pos,
                origin_sys,
                planned_distance_m,
                target_id,
                parsed.arrival_outcome.as_deref().unwrap_or("arrived"),
                options,
            )
            .await;
            return Ok(());
        }
        if !saw_active_charge
            && !parsed.charging
            && parsed.plotted
            && commit_started.elapsed() >= CAST_CHARGE_START_TIMEOUT
        {
            let _ = client.call("cast_abort", json!({})).await;
            bail!(
                "cast did not start charging within {}s after commit for {label}",
                CAST_CHARGE_START_TIMEOUT.as_secs()
            );
        }
        if commit_started.elapsed() >= CAST_LAND_TIMEOUT {
            bail!(
                "cast did not complete landing within {}s for {label}",
                CAST_LAND_TIMEOUT.as_secs()
            );
        }
    }

    if !saw_active_charge {
        let _ = client.call("cast_abort", json!({})).await;
        bail!("cast never entered charge/transit phase for {label}");
    }
    bail!("cast did not complete landing before timeout for {label}")
}

/// Waits after a landing until the game has listed what is around the ship, which it does in batches
/// up to 0.7 s apart.
pub(crate) async fn surroundings_listed(client: &mut impl GhostClient, options: &RunOptions) {
    let mut wait = up_to(FIRST_OBJECT, options.poll_interval);
    while let Ok(Some(event)) = client.wait_event(&["object_added"], wait).await
        && event["event"] == "object_added"
    {
        wait = up_to(Duration::from_millis(700), options.poll_interval);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn emit_cast_completed_decision(
    client: &mut impl GhostClient,
    label: &str,
    origin_pos: Option<[f64; 3]>,
    origin_sys: Option<u64>,
    planned_distance_m: Option<f64>,
    target_id: Option<u64>,
    outcome: &str,
    options: &RunOptions,
) {
    let Some(ref sink) = options.log else {
        return;
    };
    let (dest_pos, dest_sys) = match client.call("get_ship_state", json!({})).await {
        Ok(st) => (parse_vec3(&st["position"]), st["solar_system_id"].as_u64()),
        Err(_) => (None, None),
    };
    let measured_m = match (origin_pos, dest_pos) {
        (Some(a), Some(b)) if origin_sys.is_none() || origin_sys == dest_sys => {
            let d = norm(sub(b, a));
            (d > 1.0).then_some(d)
        }
        _ => None,
    };
    let distance_m = measured_m.or(planned_distance_m);
    sink.write(
        "decision",
        "cast_completed",
        json!({
            "source": "executor",
            "label": label,
            "outcome": outcome,
            "target_id": target_id,
            "origin_system_id": origin_sys,
            "dest_system_id": dest_sys,
            "distance_m": distance_m,
            "distance_ls": distance_m.map(|d| d / LIGHT_SECOND_M),
            "distance_ly": distance_m.map(|d| d / LIGHT_YEAR_M),
        }),
    );
}

/// Shared non-recursive escape cast helper (`cast_plot` -> align -> `cast_commit` -> land) used
/// by `guard::execute_escape_cast`, `exec/harvest` rift-extract escape, and
/// `arbiter::ShipCommand::CastToPoint`.
pub(crate) async fn execute_cast_escape_sequence(
    client: &mut impl GhostClient,
    plot_args: Value,
    label: &str,
    options: &RunOptions,
) -> Result<()> {
    let planned_distance_m = plot_args["distance"].as_f64().filter(|&d| d > 0.0);
    let target_id = plot_args["target_id"].as_u64().filter(|&id| id > 0);
    match align_cast_plot(client, &plot_args, label, false, 0.0, options).await? {
        CastAlignOutcome::Aligned { prior_arrival } => {
            commit_and_land_cast(
                client,
                label,
                prior_arrival.as_ref(),
                planned_distance_m,
                target_id,
                options,
            )
            .await
        }
        CastAlignOutcome::Blocked => bail!("{CAST_WAY_BLOCKED} for {label}"),
        CastAlignOutcome::Stopped(reason) => bail!("escape cast stopped: {reason}"),
        CastAlignOutcome::Preempted { context, .. } => bail!("{context}"),
    }
}

/// Maximum Stargate hops a single `Step::GoHome` execution will traverse.
const MAX_GO_HOME_HOPS: usize = 16;

fn extract_route_names_from_known_systems(
    reply: &Value,
    cur_sys_id: u64,
    home_sys_id: Option<u64>,
    home_sys_name: Option<&str>,
) -> Option<Vec<String>> {
    let here_name = reply["here"]["name"].as_str().unwrap_or("");
    let entry = reply["systems"].as_array()?.iter().find(|s| {
        let id_match = home_sys_id.is_some_and(|want| {
            s["id"]
                .as_u64()
                .or_else(|| s["solar_system_id"].as_u64())
                == Some(want)
        });
        let name_match = home_sys_name.is_some_and(|want| {
            s["name"]
                .as_str()
                .is_some_and(|n| n.eq_ignore_ascii_case(want))
        });
        id_match || name_match
    })?;
    let dest_id = entry["id"]
        .as_u64()
        .or_else(|| entry["solar_system_id"].as_u64())
        .unwrap_or(0);
    if dest_id != 0 && dest_id == cur_sys_id {
        return Some(Vec::new());
    }
    let jumps = entry["stargate_jumps"]
        .as_u64()
        .or_else(|| entry["jumps"].as_u64());
    if jumps.is_none() && entry["via"].as_array().is_none_or(Vec::is_empty) {
        return None;
    }
    let mut hops: Vec<String> = Vec::new();
    for v in entry["via"].as_array().into_iter().flatten() {
        let label = v
            .as_str()
            .or_else(|| v["name"].as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if let Some(name) = label
            && !name.eq_ignore_ascii_case(here_name)
            && !hops.iter().any(|h| h.eq_ignore_ascii_case(name))
        {
            hops.push(name.to_owned());
        }
    }
    if let Some(dest_name) = entry["name"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        && !dest_name.eq_ignore_ascii_case(here_name)
        && !hops.iter().any(|h| h.eq_ignore_ascii_case(dest_name))
    {
        hops.push(dest_name.to_owned());
    }
    (!hops.is_empty()).then_some(hops)
}

fn extract_route_names_from_get_route(reply: &Value, cur_sys_id: u64) -> Option<Vec<String>> {
    let arr = reply["jumps"]
        .as_array()
        .or_else(|| reply["route"].as_array())
        .or_else(|| reply["systems"].as_array())
        .or_else(|| reply["waypoints"].as_array())?;
    let mut hops = Vec::new();
    for item in arr {
        let id = item["id"]
            .as_u64()
            .or_else(|| item["solar_system_id"].as_u64());
        if id == Some(cur_sys_id) {
            continue;
        }
        let label = item
            .as_str()
            .or_else(|| item["name"].as_str())
            .or_else(|| item["solar_system_name"].as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if let Some(name) = label
            && !hops.iter().any(|h: &String| h.eq_ignore_ascii_case(name))
        {
            hops.push(name.to_owned());
        }
    }
    (!hops.is_empty()).then_some(hops)
}

/// Plans ordered Stargate hop system names from `cur_sys_id` to `(home_sys_id, home_sys_name)`
/// using read-only `list_known_systems`, non-autopilot `add_waypoint`+`get_route`+`clear_route`,
/// local `atlas.json` BFS over observed gates, or a direct visible stargate in `list_cast_targets`.
async fn plan_home_route_hops(
    client: &mut impl GhostClient,
    cur_sys_id: u64,
    home_sys_id: Option<u64>,
    home_sys_name: Option<&str>,
    atlas: Option<&ghost_world::Atlas>,
    poll_interval: Duration,
) -> Result<Vec<String>> {
    if home_sys_id.is_some_and(|h| h == cur_sys_id) {
        return Ok(Vec::new());
    }

    // 1. Read-only star map query (`list_known_systems`).
    if let Ok(rep) = client
        .call(
            "list_known_systems",
            json!({"reachable_only": true, "limit": 25}),
        )
        .await
        && let Some(hops) =
            extract_route_names_from_known_systems(&rep, cur_sys_id, home_sys_id, home_sys_name)
    {
        return Ok(hops);
    }
    if let Some(qname) = home_sys_name
        && let Ok(rep) = client
            .call(
                "list_known_systems",
                json!({"query": qname, "reachable_only": true, "limit": 25}),
            )
            .await
        && let Some(hops) =
            extract_route_names_from_known_systems(&rep, cur_sys_id, home_sys_id, Some(qname))
    {
        return Ok(hops);
    }

    // 2. Non-autopilot star map waypoint query (`add_waypoint` does not turn autopilot on).
    let sys_arg = home_sys_name
        .map(str::to_owned)
        .or_else(|| home_sys_id.map(|id| id.to_string()));
    if let Some(target_sys) = sys_arg {
        let _ = client.call("clear_route", json!({})).await;
        let wp_rep = client
            .call("add_waypoint", json!({"system": target_sys}))
            .await;
        let mut route_hops = None;
        if let Ok(wp) = wp_rep {
            let pending = wp["pending"].as_bool().unwrap_or(false);
            let attempts = if pending { 3 } else { 2 };
            for attempt in 0..attempts {
                if attempt > 0 && !poll_interval.is_zero() {
                    tokio::time::sleep(poll_interval.min(Duration::from_millis(250))).await;
                }
                if let Ok(r) = client.call("get_route", json!({})).await
                    && let Some(hops) = extract_route_names_from_get_route(&r, cur_sys_id)
                {
                    route_hops = Some(hops);
                    break;
                }
            }
        }
        let _ = client.call("clear_route", json!({})).await;
        if let Some(hops) = route_hops {
            return Ok(hops);
        }
    }

    // 3. Local `atlas.json` BFS over previously observed Stargate links.
    if let (Some(at), Some(target_id)) = (atlas, home_sys_id)
        && let Some(hops) = at.shortest_gate_route(cur_sys_id, target_id)
    {
        return Ok(hops.into_iter().map(|(_, name)| name).collect());
    }

    // 4. Direct local Stargate fallback.
    if let Some(name) = home_sys_name
        && resolve_stargate(client, name).await.is_ok()
    {
        return Ok(vec![name.to_owned()]);
    }

    bail!(
        "go_home could not find a Stargate route from system {cur_sys_id} to home (id={home_sys_id:?}, name={home_sys_name:?})"
    )
}

#[allow(clippy::too_many_arguments)]
async fn execute_go_home(
    client: &mut impl GhostClient,
    system_id: Option<u64>,
    system_name: Option<&str>,
    point: Option<[f64; 3]>,
    refuel: bool,
    shade: bool,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<Value> {
    let target_sys_id = system_id.or(options.fuel_policy.home_system_id);
    let target_sys_name = system_name
        .map(str::to_owned)
        .or_else(|| options.fuel_policy.home_system_name.clone());
    let target_point = point.or(options.fuel_policy.home_point);
    if target_sys_id.is_none() && target_sys_name.is_none() && target_point.is_none() {
        bail!(
            "go_home requires home_system_id, home_system_name, or home_point (in step or [fuel] overlay)"
        );
    }

    let mut home_opts = options.clone();
    home_opts.exempt_from_bingo = true;

    let mut route_taken: Vec<String> = Vec::new();
    let mut snap = read_safety_snapshot(client, &home_opts.limits).await?;

    for _ in 0..MAX_GO_HOME_HOPS {
        let cur_sys = snap.solar_system_id;
        let already_in_home_sys = match (target_sys_id, target_sys_name.as_deref()) {
            (Some(want_id), _) => cur_sys == want_id,
            (None, Some(want_name)) => client
                .call("get_map_info", json!({"system": ""}))
                .await
                .ok()
                .and_then(|m| extract_system_security(&m).0)
                .is_some_and(|cur_name| cur_name.eq_ignore_ascii_case(want_name)),
            (None, None) => true,
        };
        if already_in_home_sys {
            break;
        }
        let hops = plan_home_route_hops(
            client,
            cur_sys,
            target_sys_id,
            target_sys_name.as_deref(),
            home_opts.atlas.as_ref(),
            home_opts.poll_interval,
        )
        .await?;
        let Some(next_hop) = hops.first().cloned() else {
            break;
        };

        let _ = execute_cast(
            client,
            Some(&next_hop),
            None,
            None,
            refuel,
            baseline_hull_damage,
            &home_opts,
        )
        .await
        .with_context(|| format!("go_home cast to Stargate ({next_hop}) failed"))?;
        let _ = execute_jump(
            client,
            Some(&next_hop),
            None,
            baseline_hull_damage,
            &home_opts,
        )
        .await
        .with_context(|| format!("go_home jump through Stargate ({next_hop}) failed"))?;
        route_taken.push(next_hop);
        snap = read_safety_snapshot(client, &home_opts.limits).await?;
    }

    if let Some(want_id) = target_sys_id
        && snap.solar_system_id != want_id
    {
        bail!(
            "go_home stopped in system {} after {} hop(s) without reaching home system {want_id}",
            snap.solar_system_id,
            route_taken.len()
        );
    }

    // Cast to home_point if far away, then settle into the exact coordinate.
    if let Some(hp) = target_point {
        let dist = snap
            .position
            .map(|p| norm(sub(hp, p)))
            .unwrap_or(f64::INFINITY);
        if dist > crate::fuel::HOME_ARRIVAL_RADIUS_M {
            let _ = execute_cast(
                client,
                None,
                Some(hp),
                None,
                refuel,
                baseline_hull_damage,
                &home_opts,
            )
            .await
            .context("go_home cast to home_point failed")?;
            snap = read_safety_snapshot(client, &home_opts.limits).await?;
        }
        let post_dist = snap
            .position
            .map(|p| norm(sub(hp, p)))
            .unwrap_or(0.0);
        if post_dist > 500.0 {
            let mut ctx = ExecContext::new(baseline_hull_damage, &home_opts);
            let _ = travel_point_multihop(client, hp, 50.0, &mut ctx).await?;
            snap = read_safety_snapshot(client, &home_opts.limits).await?;
        }
    }

    // Guarantee we end in verified shade when `shade = true` and still sunlit.
    if shade && !snap.is_shaded(home_opts.limits.sunlit_k) {
        let shade_step = Step::Shade {
            radius: None,
            clearance: None,
        };
        let _ = Box::pin(execute_step(
            client,
            0,
            &shade_step,
            baseline_hull_damage,
            &home_opts,
        ))
        .await?;
        snap = read_safety_snapshot(client, &home_opts.limits).await?;
    }

    let shaded = snap.is_shaded(home_opts.limits.sunlit_k);
    let summary = json!({
        "action": "go_home",
        "hops_jumped": route_taken.len(),
        "route_taken": route_taken,
        "final_system_id": snap.solar_system_id,
        "shaded": shaded,
    });
    if let Some(ref sink) = home_opts.log {
        sink.write("decision", "go_home_completed", summary.clone());
    }
    Ok(summary)
}

/// Maximum Stargate surface distance (m) accepted by `jump`.
const JUMP_RANGE_M: f64 = 2_500.0;
/// Target distance (m) we close to before calling `jump` (50 m margin inside 2,500 m).
const JUMP_APPROACH_TARGET_M: f64 = 2_450.0;
/// Guided `fly_to` gap (m) used during normal Stargate approach.
const JUMP_APPROACH_GAP_M: f64 = 1_500.0;
/// Tighter guided `fly_to` gap (m) used if `jump` still reports out-of-range.
const JUMP_RETRY_APPROACH_GAP_M: f64 = 1_000.0;
/// How long to wait for the system behind a gate to load. The game's reference says to try again in a minute.
const SYSTEM_LOADS: Duration = Duration::from_secs(180);
/// Upper bound (m) on how far `execute_jump` will approach on grid without casting closer first.
const JUMP_MAX_APPROACH_DIST_M: f64 = 500_000.0;
/// Maximum sublight approach cycles when `fly_to` terminates early while still closing.
const MAX_JUMP_APPROACH_ATTEMPTS: usize = 12;

fn is_jump_out_of_range_error(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    lower.contains("within 2500")
        || lower.contains("get within")
        || lower.contains("too_far")
        || lower.contains("out_of_range")
        || lower.contains("out of range")
}

/// Orders a jump, and orders it again while the server still loads the system on the other side. The game holds
/// such an order for 5 to 8 s before it refuses it, in which nothing is read, so the ship and what is around it are
/// looked at before the next one.
async fn order_jump(client: &mut impl GhostClient, ball_id: &str, ctx: &mut ExecContext<'_>) -> Result<Value> {
    const DOING: &str = "waiting for the system behind the gate to load";
    let gives_up = Instant::now() + SYSTEM_LOADS;
    loop {
        let ordered = Instant::now();
        let reply = client.call("jump", json!({"ball_id": ball_id})).await;
        let is_loading = reply.as_ref().is_err_and(|err| err.to_string().contains("JumpFailed_Loading"));
        if !is_loading || Instant::now() >= gives_up {
            return reply;
        }
        let pause = ctx.options.poll_interval.saturating_sub(ordered.elapsed());
        ctx.watch(client, &[], pause, DOING).await?;
        ctx.look(client, DOING).await?;
    }
}

async fn execute_jump(
    client: &mut impl GhostClient,
    gate_to: Option<&str>,
    target: Option<&Target>,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<Value> {
    let snap = read_safety_snapshot(client, &options.limits).await?;
    ensure_certified(
        "jump",
        certify_jump_live(client, &snap, &options.avoid_zones).await,
    )?;
    let start_system = snap.solar_system_id;

    let (ball_id, label, resolved_dist_m) = if let Some(g) = gate_to {
        let gate = resolve_stargate(client, g).await?;
        let bid = gate
            .ball_id
            .with_context(|| format!("Stargate to \"{g}\" not visible on local overview"))?;
        (
            bid,
            format!("gate_to:{g}"),
            gate.distance_m.is_finite().then_some(gate.distance_m),
        )
    } else if let Some(t) = target {
        let resolved = resolve_target(client, t).await?;
        (
            resolved.ball_id,
            t.describe(),
            resolved
                .distance_m
                .is_finite()
                .then_some(resolved.distance_m),
        )
    } else {
        bail!("jump requires gate_to or target");
    };

    let dir_reply = client
        .call("get_direction", json!({"ball_id": ball_id}))
        .await
        .ok();
    let mut dist = dir_reply
        .as_ref()
        .and_then(|d| d["distance"].as_f64())
        .or(resolved_dist_m)
        .unwrap_or(0.0);

    if dist > JUMP_MAX_APPROACH_DIST_M {
        bail!(
            "Stargate {label} is {:.1} km away (> {:.0} km max jump approach; cast closer first)",
            dist / 1_000.0,
            JUMP_MAX_APPROACH_DIST_M / 1_000.0
        );
    }

    // Long Stargate approaches (e.g. landing 12-500 km off-gate after a site cast) go by Leap first, instead of
    // crawling sublight for minutes and timing out `max_flight_polls`.
    if dist >= MULTIHOP_LEAP_MIN_M
        && let Some(ball) = snap.position.zip(dir_reply.as_ref()).and_then(|(here, way)| place_told(way, here))
    {
        wait_for_flight_unsuppressed(client, options).await;
        let mut exec_ctx = ExecContext::new(baseline_hull_damage, options);
        travel_to_gate(client, &ball, JUMP_APPROACH_TARGET_M - 50.0, &mut exec_ctx).await?;
        dist = client
            .call("get_direction", json!({"ball_id": ball_id}))
            .await
            .ok()
            .and_then(|d| d["distance"].as_f64())
            .unwrap_or(0.0);
    }

    // Close within JUMP_APPROACH_TARGET_M (2,450 m) with a progress-checked loop so transient
    // early `fly_to` terminations (such as post-cast suppression or "pilot took control" while
    // the ship is still closing) continue approaching instead of firing an out-of-range `jump`.
    if dist > JUMP_APPROACH_TARGET_M {
        let mut no_progress_streak = 0u32;
        for _ in 0..MAX_JUMP_APPROACH_ATTEMPTS {
            fly_object_guarded(
                client,
                &ball_id,
                JUMP_APPROACH_GAP_M,
                baseline_hull_damage,
                options,
            )
            .await?;
            let Some(new_dist) = client
                .call("get_direction", json!({"ball_id": ball_id}))
                .await
                .ok()
                .and_then(|d| d["distance"].as_f64())
            else {
                dist = 0.0;
                break;
            };
            if new_dist <= JUMP_APPROACH_TARGET_M {
                dist = new_dist;
                break;
            }
            if new_dist < dist - 10.0 {
                no_progress_streak = 0;
            } else {
                no_progress_streak += 1;
            }
            dist = new_dist;
            if no_progress_streak >= 2 {
                break;
            }
        }
        if dist > JUMP_RANGE_M {
            bail!(
                "could not close within {:.0} m jump range of {label} (stopped at {dist:.0} m)",
                JUMP_RANGE_M
            );
        }
    }

    let pre = read_safety_snapshot(client, &options.limits).await?;
    ensure_certified(
        "jump",
        certify_jump_live(client, &pre, &options.avoid_zones).await,
    )?;
    let mut ctx = ExecContext::new(baseline_hull_damage, options);
    let jump_reply = match Box::pin(order_jump(client, &ball_id, &mut ctx)).await {
        Ok(rep) => rep,
        Err(err) if is_jump_out_of_range_error(&err.to_string()) => {
            fly_object_guarded(
                client,
                &ball_id,
                JUMP_RETRY_APPROACH_GAP_M,
                baseline_hull_damage,
                options,
            )
            .await?;
            let retry_pre = read_safety_snapshot(client, &options.limits).await?;
            ensure_certified(
                "jump",
                certify_jump_live(client, &retry_pre, &options.avoid_zones).await,
            )?;
            Box::pin(order_jump(client, &ball_id, &mut ctx)).await?
        }
        Err(err) => return Err(err),
    };
    let gate_type = jump_reply["gate"].as_str().map(str::to_owned);

    let mut lease = LeaseKeeper::for_options(options);
    let poll = options.poll_interval;
    let mut patience = Patience::new(options.max_flight_polls.min(30), poll);
    while patience.wait(client, &["jumped"], poll).await {
        lease.tick(client).await;
        if let Ok(mut state) = client.call("get_ship_state", json!({})).await {
            let new_sys = state["solar_system_id"].as_u64().unwrap_or(start_system);
            if new_sys != 0 && new_sys != start_system {
                // The game names the new system first, while the ship still has its old id and place.
                // Then it gives neither, and then the ship is there, with a new id.
                let mut loading = Patience::new(6, poll);
                while (state["position"].is_null() || state["ball_id"].as_str() == snap.ship_ball_id.as_deref())
                    && loading.wait(client, &[], SOON.min(poll)).await
                {
                    lease.tick(client).await;
                    if let Ok(now) = client.call("get_ship_state", json!({})).await {
                        state = now;
                    }
                }
                let map_info = if options.log.is_some() {
                    client
                        .call("get_map_info", json!({"system": ""}))
                        .await
                        .ok()
                } else {
                    None
                };
                let (dest_name, dest_security, dest_status) = map_info
                    .as_ref()
                    .map(extract_system_security)
                    .unwrap_or((None, None, None));
                if let Some(ref sink) = options.log {
                    sink.write(
                        "decision",
                        "gate_jump",
                        json!({
                            "source": "executor",
                            "gate": label,
                            "gate_type": gate_type,
                            "origin_system_id": start_system,
                            "dest_system_id": new_sys,
                            "dest_system_name": dest_name,
                            "dest_security": dest_security,
                            "dest_status": dest_status,
                        }),
                    );
                }
                return Ok(json!({
                    "gate": label,
                    "gate_type": gate_type,
                    "from_system": start_system,
                    "to_system": new_sys,
                    "dest_security": dest_security,
                    "dest_status": dest_status,
                }));
            }
        }
    }
    Ok(json!({"gate": label, "gate_type": gate_type, "jumped": true}))
}

#[allow(clippy::too_many_arguments)]
async fn execute_craft(
    client: &mut impl GhostClient,
    module: Option<&ModuleTarget>,
    module_id: Option<u64>,
    recipe_id: u64,
    runs: Option<u64>,
    keep: &[String],
    fit: bool,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<Value> {
    let mtarget = match (module, module_id) {
        (Some(m), _) => m.clone(),
        (None, Some(id)) => ModuleTarget::ById(id),
        (None, None) => bail!("craft requires module or module_id"),
    };
    let snap = read_safety_snapshot(client, &options.limits).await?;
    if let Some((dist_m, why)) = crate::safety::craft_player_hold(&snap, false, &[]) {
        bail!(
            "craft held: {why} ({:.1} km away)",
            dist_m / 1000.0
        );
    }
    let resolved = resolve_module(client, &mtarget).await?;

    // A facility takes one job at a time, so what it has made or is still making comes out first.
    if let Ok(ind) = client.call("list_industry", json!({})).await {
        match module_job_state(&ind, &resolved.module_id).as_deref() {
            Some("ready") => {
                client.call("collect_output", json!({"module_id": resolved.module_id})).await?;
            }
            Some("running") => {
                collect_when_done(client, &resolved, baseline_hull_damage, options).await?;
            }
            _ => {}
        }
    }

    let started = start_job(client, &resolved.module_id, recipe_id, Some(runs.unwrap_or(1)), keep).await;
    if let Err(err) = started {
        // Respect game's "at most N" stack cap cleanly if requested runs exceed available stacks.
        if let Some(cap) = err
            .to_string()
            .split("at most ")
            .nth(1)
            .and_then(|s| s.split(|c: char| !c.is_ascii_digit()).next())
            .and_then(|n| n.parse::<u64>().ok())
            && cap > 0
        {
            start_job(client, &resolved.module_id, recipe_id, Some(cap), keep).await?;
        } else {
            return Err(err);
        }
    }

    let Some(collected) = collect_when_done(client, &resolved, baseline_hull_damage, options).await? else {
        return Ok(json!({
            "module": resolved.type_name,
            "recipe_id": recipe_id,
            "state": "idle",
        }));
    };
    if fit {
        fit_collected(client, &collected).await;
    }
    Ok(json!({
        "module": resolved.type_name,
        "recipe_id": recipe_id,
        "collected": collected,
    }))
}

/// Waits for the job that a facility runs, and collects it. `None` when the facility turns out to have none.
///
/// Monitors safety meanwhile, wakes at once on `industry_job_ready`, and otherwise looks again within 30 s.
async fn collect_when_done(
    client: &mut impl GhostClient,
    facility: &ResolvedModule,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<Option<Value>> {
    let industry_poll = options.poll_interval.min(Duration::from_secs(30));
    let mut patience = Patience::new(options.max_flight_polls, industry_poll);
    while patience.wait(client, &["industry_job_ready"], industry_poll).await {
        let snap = read_safety_snapshot(client, &options.limits).await?;
        if let SafetyVerdict::Refuse(reasons) =
            evaluate_inflight(&snap, baseline_hull_damage, &options.limits)
        {
            bail!("craft aborted while waiting on job for safety: {}", reasons.join("; "));
        }
        let ind = client.call("list_industry", json!({})).await?;
        match module_job_state(&ind, &facility.module_id).as_deref() {
            Some("ready") | Some("complete") | Some("done") => {
                return match client.call("collect_output", json!({"module_id": facility.module_id})).await {
                    Ok(v) => Ok(Some(v)),
                    Err(err) if is_no_active_job_error(&err.to_string()) => {
                        Ok(Some(json!({"skipped": true, "reason": err.to_string()})))
                    }
                    Err(err) => Err(err),
                };
            }
            Some("idle") | None => return Ok(None),
            _ => {}
        }
    }
    bail!("craft job on {} did not finish before timeout", facility.type_name)
}

pub(crate) fn is_no_active_job_error(reason: &str) -> bool {
    let low = reason.to_ascii_lowercase();
    low.contains("facility has no job") || low.contains("start_job first")
}

pub(crate) fn module_job_state(industry: &Value, module_id: &Value) -> Option<String> {
    industry["modules"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|m| m.get("module_id") == Some(module_id))
        .and_then(|m| m["job"]["state"].as_str())
        .map(str::to_owned)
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

/// Runs one step under the continuous guard wrapper: if a recoverable safety-chain contact
/// (`Heat` or `StrainAndCorruption`, where `contact.drops_mission() == false`) preempts the step
/// and `options.auto_resume` is true, cools in shade until `ghost_world::safety_filter::chain`
/// closes and automatically resumes the step (up to `options.max_guard_resumes`).
/// `baseline_hull_damage` is that of the ship the pilot sits in: a step that boards another sets it anew.
pub(crate) async fn execute_step_with_guard_resume(
    client: &mut impl GhostClient,
    idx: usize,
    step: &Step,
    baseline_hull_damage: &mut f64,
    options: &RunOptions,
) -> Result<StepOutcome> {
    let max_resumes = if options.auto_escape && options.auto_resume {
        options.max_guard_resumes
    } else {
        0
    };
    let mut indoors = options.clone();
    indoors.limits.indoors = step.is_indoors();
    let options = &indoors;
    let mut resumes = 0usize;
    loop {
        match Box::pin(execute_step(client, idx, step, *baseline_hull_damage, options)).await {
            Ok(mut out) => {
                if step.boards_a_ship() {
                    let boarded = read_safety_snapshot(client, &options.limits).await?;
                    *baseline_hull_damage = boarded.hull_damage;
                }
                if resumes > 0
                    && let Some(obj) = out.detail.as_object_mut()
                {
                    obj.insert("guard_resumes".into(), json!(resumes));
                }
                return Ok(out);
            }
            Err(err) => {
                let Some(preempt) = err.downcast_ref::<RecoverablePreemption>() else {
                    return Err(err);
                };
                if resumes >= max_resumes {
                    bail!(
                        "step {idx} ({}) exceeded max guard resumes ({max_resumes}) after {}: {preempt}",
                        step.kind(),
                        preempt.reason
                    );
                }
                cool_and_wait_for_closed_chain(client, *baseline_hull_damage, options).await?;
                resumes += 1;
            }
        }
    }
}

pub(crate) async fn handle_inflight_abort(
    client: &mut impl GhostClient,
    snap: &SafetySnapshot,
    label: &str,
    reasons: &[String],
    options: &RunOptions,
) -> anyhow::Error {
    Box::pin(handle_inflight_abort_inner(
        client, snap, label, reasons, options,
    ))
    .await
}

async fn handle_inflight_abort_inner(
    client: &mut impl GhostClient,
    snap: &SafetySnapshot,
    label: &str,
    reasons: &[String],
    options: &RunOptions,
) -> anyhow::Error {
    if !options.auto_escape {
        let _ = client.call("stop", json!({})).await;
        return anyhow::anyhow!("{label}: {}", reasons.join("; "));
    }

    let (mut ws, mut chain_state) =
        evaluate_guard_chain(client, snap, snap.hull_damage, None, options).await;
    let attacked = !snap.aggressors.is_empty()
        || reasons.iter().any(|r| r.contains("hull damage") || r == UNDER_FIRE || r == LOCKED)
        || options.signals.as_ref().is_some_and(|signals| signals.tells_of_attack());

    // Players who do nothing are left behind by Leap, and the step goes on from where they are no danger.
    let beside_them = snap.danger.as_ref().is_some_and(Exposure::must_leave);
    if beside_them && !attacked && stays_in_shade(&chain_state, snap, &options.limits) {
        let _ = client.call("stop", json!({})).await;
        let reasons = reasons.join("; ");
        return anyhow::anyhow!("{label}: {reasons}; stays in shade, because the sunlight outside would kill the ship");
    }
    let mut after = None;
    if beside_them && !attacked
        && let ChainState::Open { plan, .. } = &chain_state
        && let Some((escape, look)) = step_aside(client, snap, &ws, plan.as_ref(), options).await
    {
        (ws, chain_state) = evaluate_guard_chain(client, &look, snap.hull_damage, None, options).await;
        let is_safe = chain_state.is_closed()
            && matches!(evaluate_inflight(&look, snap.hull_damage, &options.limits), SafetyVerdict::Safe);
        if let Some(ref sink) = options.log {
            let chance = look.danger.as_ref().map(|danger| danger.death_chance);
            sink.write("decision", "step_aside", json!({"escape": escape, "is_safe": is_safe, "death_chance": chance}));
        }
        if is_safe {
            let reason = format!("{label}: {}", reasons.join("; "));
            return RecoverablePreemption { contact: SafetyContact::Company, reason, escape }.into();
        }
        after = Some(look);
    }
    let snap = after.as_ref().unwrap_or(snap);
    let hard_threat = attacked || !company_refusals(snap, &options.limits).is_empty();

    let (contact_opt, plan_opt) = match &chain_state {
        ChainState::Open { contact, plan, .. } => (Some(*contact), plan.clone()),
        ChainState::Closed { best_backup, .. } => (None, Some(best_backup.clone())),
    };

    let plan_to_fly = match plan_opt {
        Some(p) => Some(p),
        None => evaluate_backup_decision(&ws).1,
    };

    match escape_into_shade(client, snap, &ws, plan_to_fly.as_ref(), options).await {
        Ok(exec) => {
            if options.auto_resume
                && !hard_threat
                && let Some(contact) = contact_opt
                && !contact.drops_mission()
            {
                return RecoverablePreemption {
                    contact,
                    reason: reasons.join("; "),
                    escape: exec,
                }
                .into();
            }
            anyhow::anyhow!(
                "{label}: {}; executed ghost-world backup: {} (salve={}, psyche={}, leap={}, cast={}, shaded={})",
                reasons.join("; "),
                exec.action,
                exec.thermal_salve_used,
                exec.psyche_inoc_used,
                exec.leap_used,
                exec.cast_escaped,
                exec.reached_shade
            )
        }
        Err(err) => {
            let _ = client.call("stop", json!({})).await;
            anyhow::anyhow!(
                "{label}: {}; backup execution failed ({err:#}); ship stopped",
                reasons.join("; ")
            )
        }
    }
}

/// Evaluates `ghost_world::safety_filter` against live telemetry, records a replayable
/// `psf_snapshot` if telemetry logging is enabled, and executes the highest-ranked emergency
/// backup plan via `guard::escape_into_shade`.
pub async fn execute_backup_plan(
    client: &mut impl GhostClient,
    snap: &SafetySnapshot,
    options: &RunOptions,
) -> Result<BackupExecution> {
    let mut ws = build_live_world_state(client, snap, &options.avoid_zones).await;
    options.add_known_shade(snap.solar_system_id, &mut ws);
    let (decision, plan) = evaluate_backup_decision(&ws);
    if let Some(ref sink) = options.log {
        sink.write_gate_snapshot(
            "backup_preempt",
            None,
            "execute_backup_plan",
            &ws,
            &ProposedAction::PreemptibleStep { target_pos: None },
            &decision,
        );
    }
    escape_into_shade(client, snap, &ws, plan.as_ref(), options).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::leap_game::{LeapGame, THEIRS};
    use crate::step::parse_mission_str;
    use gmind_client::MockClient;

    #[tokio::test(start_paused = true)]
    async fn a_heat_escape_beside_a_ship_that_is_no_danger_comes_back_to_its_step() {
        let start = [500_000.0, 0.0, 0.0];
        let rock = [500_000.0, 0.0, 60_000.0];
        let mut game = LeapGame::new(start, rock, 102.0);
        game.rock = Some((rock, 6_000.0));
        game.players = vec![("Neighbour", [500_000.0, 22_900.0, 0.0], [0.0; 3])];
        for heat in [0.0, 0.92] {
            let shell = json!({"shell_points": 2.0, "shell_points_cap": 100.0, "effects": [{"key": "heat", "grace": heat}]});
            game.mock.push_reply("get_shell_status", shell);
        }
        let steps = parse_mission_str(r#"[{"do": "wait", "seconds": 5}]"#).unwrap();
        let report = run_mission(&mut game, &steps, &RunOptions::default()).await.unwrap();
        assert_eq!(report.steps[0].detail["guard_resumes"], 1, "{:?}", report.steps[0].detail);
    }

    /// Runs a wait of 5 s with a ship that is too hot for the sun, and returns the report of the step.
    async fn wait_in_the_sun(game: &mut LeapGame) -> Result<StepOutcome> {
        for heat in [0.0, 0.92] {
            let shell = json!({"shell_points": 2.0, "shell_points_cap": 100.0, "effects": [{"key": "heat", "grace": heat}]});
            game.mock.push_reply("get_shell_status", shell);
        }
        let steps = parse_mission_str(r#"[{"do": "wait", "seconds": 5}]"#).unwrap();
        let mut report = Box::pin(run_mission(game, &steps, &RunOptions::default())).await?;
        Ok(report.steps.remove(0))
    }

    #[tokio::test(start_paused = true)]
    async fn an_escape_inside_a_step_goes_on_until_the_ship_is_in_shade() {
        // At 78 m/s the far one is 3 min away.
        let far = ("rock-2", [500_000.0, 0.0, -14_000.0], 60.0);
        let next = ("rock-2", [500_000.0, 0.0, -6_000.0], 60.0);
        for (tag, mut game, others, flights) in [
            ("small", LeapGame::with_small_rock(), vec![], 1),
            ("next", LeapGame::with_deceptive_rock(), vec![next], 2),
            ("far", LeapGame::with_deceptive_rock(), vec![far], 2),
        ] {
            (game.others, game.arrives_mps) = (others, 27.0);
            if tag == "far" {
                game.strip();
            }
            let waited = wait_in_the_sun(&mut game).await.unwrap();
            assert_eq!(waited.detail["guard_resumes"], 1, "{tag}: {:?}", game.flown_from);
            assert!(game.shaded(), "{tag}: {:?} {:?}", game.position, game.flown_from);
            assert_eq!(game.flown_from.len(), flights, "{tag}: {:?}", game.flown_from);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn an_escape_inside_a_step_casts_away_when_the_next_shade_is_far() {
        for (tag, next_m, casts) in [("near", 3_000.0, 0), ("far", -5_000.0, 1)] {
            let mut game = LeapGame::with_deceptive_rock();
            game.fit_cast_gear();
            game.others = vec![("rock-2", [500_000.0, 0.0, next_m], 60.0)];
            wait_in_the_sun(&mut game).await.unwrap();
            assert_eq!(game.casts.len(), casts, "{tag}: {:?}", game.flown_from);
            assert!(game.shaded(), "{tag}: {:?}", game.position);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_step_does_not_wait_in_the_sun_for_the_ship_to_cool_down() {
        let mut game = LeapGame::with_deceptive_rock();
        let err = wait_in_the_sun(&mut game).await.unwrap_err().to_string();
        assert!(err.starts_with("no shade to cool down in") && !game.shaded(), "{err}");
        let stood_s = game.time_s - game.flown_from.last().unwrap().0;
        assert!(stood_s < 20.0, "{stood_s:.0} s after its last order: {:?}", game.flown_from);
    }

    #[tokio::test(start_paused = true)]
    async fn the_damage_of_a_ship_that_a_mission_boards_is_no_hit() {
        let by_step = r#"{"do": "board_ship", "target": "1"}"#;
        let by_call = r#"{"do": "call", "command": "board_ship", "arguments": {"ball_id": 1}}"#;
        for board in [by_step, by_call] {
            let mut game = LeapGame::with_two_ships().await;
            game.boards_s = vec![0.0];
            game.others = vec![("1", [502_100.0, 0.0, 0.0], 10.0)];
            game.pass(1.0).await;
            let mission = format!(r#"[{board}, {{"do": "wait", "seconds": 5}}]"#);
            let steps = parse_mission_str(&mission).unwrap();
            let options = RunOptions { allow_raw_call: true, ..RunOptions::default() };
            let report = run_mission(&mut game, &steps, &options).await.unwrap();
            assert_eq!((report.preflight.hull_damage, game.ship.hull_damage), (0.0, 65.3));
            assert_eq!(report.steps[1].detail["guard_resumes"], Value::Null, "{board}");
        }
    }

    #[tokio::test]
    async fn only_the_daemon_flies_a_round_that_repeats() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        let steps = parse_mission_str(r#"[{"do": "undock"}, {"do": "wreck_round", "repeat": true}]"#).unwrap();
        let refused = run_mission(&mut client, &steps, &RunOptions::default()).await.unwrap_err();
        assert!(refused.to_string().starts_with("step 1 (wreck_round) repeats, which only the daemon does"), "{refused}");
        assert!(client.history().is_empty(), "{:?}", client.history());
        let plan = run_mission(&mut client, &steps, &RunOptions { dry_run: true, ..RunOptions::default() }).await;
        assert_eq!(plan.unwrap().steps[1].detail["repeat"], true);
    }

    fn seed_safe_space(client: &mut MockClient) {
        client.set_default(
            "get_ship_state",
            json!({
                "in_space": true,
                "ball_id": "self-1",
                "ship_name": "Starter",
                "type_name": "Reflex",
                "solar_system_id": 1,
                "position": [10_000.0, 0.0, 0.0],
                "speed": 0.0
            }),
        );
        client.set_default(
            "get_temperature",
            json!({"external": 520.0, "internal": 180.0, "overheat_at": 500.0}),
        );
        client.set_default(
            "get_shell_status",
            json!({"shell_points": 2.0, "shell_points_cap": 100.0}),
        );
        client.set_default(
            "get_vitals",
            json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 200.0, "capacitor_capacity": 200.0, "fuel": 400.0}),
        );
        client.set_default("list_ships", json!({"ships": []}));
        client.set_default(
            "list_nearby",
            json!({
                "objects": [
                    {"ball_id": "ast-1", "category_name": "Asteroid", "type_name": "Silicate", "distance": 1_500.0}
                ]
            }),
        );
        client.set_default(
            "get_direction",
            json!({"direction": [1.0, 0.0, 0.0], "centre_distance": 1_700.0, "distance": 1_500.0}),
        );
        client.set_default(
            "list_landmarks",
            json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}),
        );
        client.set_default("fly_to", json!({"ok": true}));
        client.set_default("stop", json!({"ok": true}));
        client.set_default("get_flight_input", json!({"guided": {"flight": null}}));
    }

    #[tokio::test]
    async fn dry_run_plans_asteroid_shade_without_mutating() {
        let mut client = MockClient::new();
        client.set_holds_lease(false);
        client.set_strict_lease_check(true);
        seed_safe_space(&mut client);

        let steps = parse_mission_str(
            r#"[
                {"do": "travel", "target": {"category": "Asteroid"}, "shade": true},
                {"do": "wait", "seconds": 10}
            ]"#,
        )
        .unwrap();

        let report = run_mission(
            &mut client,
            &steps,
            &RunOptions {
                dry_run: true,
                poll_interval: Duration::ZERO,
                ..RunOptions::default()
            },
        )
        .await
        .unwrap();

        assert!(report.dry_run);
        assert_eq!(report.steps.len(), 2);
        assert_eq!(report.steps[0].detail["action"], "fly_to_shade");
        assert_eq!(report.steps[0].detail["target_ball_id"], "ast-1");
        assert!(!client.history().iter().any(|c| c.command == "fly_to"));
    }

    #[tokio::test]
    async fn live_run_flies_into_shade_and_waits() {
        let mut client = MockClient::new();
        client.set_holds_lease(true);
        client.set_strict_lease_check(true);
        seed_safe_space(&mut client);

        // Preflight reads sunlit (520 K); once the flight polls, external drops to 80 K (shaded).
        client.push_reply(
            "get_temperature",
            json!({"external": 520.0, "internal": 180.0, "overheat_at": 500.0}),
        );
        client.set_default(
            "get_temperature",
            json!({"external": 80.0, "internal": 140.0, "overheat_at": 500.0}),
        );

        let steps = parse_mission_str(
            r#"[
                {"do": "travel", "target": {"category": "Asteroid"}, "shade": true},
                {"do": "wait", "seconds": 1}
            ]"#,
        )
        .unwrap();

        let report = run_mission(
            &mut client,
            &steps,
            &RunOptions {
                dry_run: false,
                poll_interval: Duration::from_millis(500),
                ..RunOptions::default()
            },
        )
        .await
        .unwrap();

        assert_eq!(report.steps.len(), 2);
        assert_eq!(report.steps[0].detail["shaded"], true);
        let fly = client
            .history()
            .iter()
            .find(|c| c.command == "fly_to")
            .expect("should call fly_to");
        // Asteroid centre at [11700, 0, 0], radius 200, clearance 300 -> x = 12200.
        assert_eq!(fly.arguments["x"], json!(12_200.0));
        assert_eq!(fly.arguments["go_around"], json!(true));
    }

    const ROCK: [f64; 3] = [500_000.0, 0.0, 0.0];

    /// A ship this far from a rock 1 km in radius, on the side of it that `way` points to. The sun is on the
    /// side of `[-1, 0, 0]`.
    fn beside_a_rock(way: [f64; 3], distance_m: f64) -> LeapGame {
        let here = std::array::from_fn(|i| ROCK[i] + distance_m * way[i]);
        let mut game = LeapGame::new(here, ROCK, 60.0);
        (game.rock, game.sunny_k) = (Some((ROCK, 1_000.0)), 200.0);
        game
    }

    #[tokio::test(start_paused = true)]
    async fn most_of_the_way_to_a_far_object_goes_by_leap() {
        let mut game = beside_a_rock([0.6, 0.0, 0.8], 60_000.0);
        let fly = r#"[{"do": "travel", "target": {"category": "Asteroid"}, "gap": 300.0}]"#;
        let fly = parse_mission_str(fly).unwrap();
        run_mission(&mut game, &fly, &RunOptions::default()).await.unwrap();
        let left_m = norm(sub(ROCK, game.position)) - 1_000.0;
        assert!((left_m - 300.0).abs() < 60.0, "{left_m:.0} m left");
        assert_eq!(game.engaged.len(), 1);
        assert!(game.time_s < 75.0, "there after {:.0} s", game.time_s);
    }

    #[tokio::test(start_paused = true)]
    async fn the_shaded_side_of_a_rock_is_reached_from_every_side() {
        let fly = r#"[{"do": "travel", "target": {"category": "Asteroid"}, "shade": true}]"#;
        let fly = parse_mission_str(fly).unwrap();
        for way in [[-1.0, 0.0, 0.0], [-0.8, 0.0, 0.6], [0.0, 0.0, 1.0], [0.8, 0.0, 0.6], [1.0, 0.0, 0.0]] {
            for (distance_m, leaps, longest_s) in [(200_000.0, 1, 110.0), (60_000.0, 1, 90.0), (8_000.0, 0, 150.0)] {
                let mut game = beside_a_rock(way, distance_m);
                let report = run_mission(&mut game, &fly, &RunOptions::default()).await.unwrap();
                let case = format!("{distance_m} m to the side of {way:?}");
                let left_m = norm(sub([501_300.0, 0.0, 0.0], game.position));
                assert!(left_m < 110.0, "{case}: {left_m:.0} m left");
                assert_eq!(report.steps[0].detail["shaded"], true, "{case}");
                assert_eq!(game.engaged.len(), leaps, "{case}");
                assert!(game.time_s < longest_s, "{case}: there after {:.0} s", game.time_s);
            }
            // A rock so large that a Leap at the place itself would end in it, and one with a shadow that only
            // its real shape gives away.
            for (radius_m, hull) in [(4_000.0, None), (1_000.0, Some(([0.0, 1_000.0, 0.0], 700.0)))] {
                let mut game = beside_a_rock(way, 60_000.0);
                (game.rock, game.rock_hull) = (Some((ROCK, radius_m)), hull);
                let report = run_mission(&mut game, &fly, &RunOptions::default()).await.unwrap();
                let detail = &report.steps[0].detail;
                assert_eq!((&detail["shaded"], game.engaged.len()), (&json!(true), 1), "{way:?}: {detail}");
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_flight_that_finds_no_way_is_no_arrival() {
        let to_the_rock = r#""do": "travel", "target": {"category": "Asteroid"}"#;
        // The start of a Leap orders its flight again while the ship does not turn.
        for (distance_m, step, orders) in [
            (5_000.0, format!(r#"{to_the_rock}, "gap": 300.0"#), 1),
            (60_000.0, format!(r#"{to_the_rock}, "gap": 300.0"#), 2),
            (5_000.0, format!(r#"{to_the_rock}, "shade": true"#), 1),
            (5_000.0, r#""do": "travel", "point": [500000.0, 3000.0, 0.0]"#.into(), 1),
            (5_000.0, r#""do": "route", "point": [500000.0, 3000.0, 0.0]"#.into(), 1),
            (5_000.0, r#""do": "shade""#.into(), 1),
        ] {
            let mut game = beside_a_rock([0.0, 0.0, 1.0], distance_m);
            (game.blocked, game.sunny_k) = (usize::MAX, 300.0);
            let fly = parse_mission_str(&format!("[{{{step}}}]")).unwrap();
            let failed = run_mission(&mut game, &fly, &RunOptions::default()).await.unwrap_err();
            assert!(format!("{failed:#}").contains("blocked: something is in the way"), "{step}: {failed:#}");
            assert_eq!(game.flown_from.len(), orders, "{step}, {distance_m} m");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn no_travel_leads_to_an_object_in_an_avoid_zone() {
        let zone = AvoidZone { name: "Ambush".into(), solar_system_id: None, position: ROCK, radius_m: 30_000.0 };
        let opts = RunOptions { avoid_zones: vec![zone], ..RunOptions::default() };
        for more in [r#""gap": 300.0"#, r#""shade": true"#] {
            let mut game = beside_a_rock([0.6, 0.0, 0.8], 60_000.0);
            let fly = format!(r#"[{{"do": "travel", "target": {{"category": "Asteroid"}}, {more}}}]"#);
            let refused = run_mission(&mut game, &parse_mission_str(&fly).unwrap(), &opts).await.unwrap_err();
            assert!(format!("{refused:#}").contains("Ambush"), "{refused:#}");
            assert_eq!((game.flown_from.len(), game.engaged.len()), (0, 0));
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_cast_ends_with_its_surroundings_listed_and_the_next_flight_waits_for_the_ship() {
        let landing = [900_000.0, 0.0, 0.0];
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], landing, 40.0);
        let cast = parse_mission_str(r#"[{"do": "cast", "point": [900000.0, 0.0, 0.0]}]"#).unwrap();
        run_mission(&mut game, &cast, &RunOptions::default()).await.unwrap();
        let after_s = game.time_s - game.landed_s;
        assert!((0.96..2.0).contains(&after_s), "ended {after_s:.1} s after the landing");

        let fly = r#"[{"do": "travel", "point": [900000.0, 0.0, 1000.0], "gap": 100.0}]"#;
        let fly = parse_mission_str(fly).unwrap();
        run_mission(&mut game, &fly, &RunOptions::default()).await.unwrap();
        assert_eq!((game.too_early, game.flown_from.len()), (0, 1));
        let left_m = norm(sub([900_000.0, 0.0, 1_000.0], game.position));
        assert!((left_m - 100.0).abs() < 60.0, "{left_m:.0} m left");
        let took_s = game.time_s - game.landed_s;
        assert!(took_s < 28.0, "at the point {took_s:.1} s after the landing");
    }

    #[tokio::test(start_paused = true)]
    async fn a_cast_that_our_own_locus_catches_has_arrived() {
        let (here, home) = ([172.0e9, 0.0, 0.0], [82.0e9, 0.0, 0.0]);
        let cast = r#"[{"do": "cast", "point": [82e9, 0.0, 0.0], "refuel": false}]"#;
        let cast = parse_mission_str(cast).unwrap();
        for ours in [true, false] {
            let mut game = LeapGame::new(here, home, 40.0);
            game.locus = Some((home, ours));
            let ended = run_mission(&mut game, &cast, &RunOptions::default()).await;
            let why = ended.as_ref().err().map(|err| format!("{err:#}")).unwrap_or_default();
            assert_eq!((ended.is_ok(), why.contains(CAUGHT_BY_OTHERS)), (ours, !ours), "{why}");
            let off_m = norm(sub(game.position, home));
            assert!((off_m - 5_342.0).abs() < 1.0, "{off_m:.0} m from the Locus");
        }
    }

    #[tokio::test]
    async fn the_nearest_ship_or_gate_is_what_caught_a_cast() {
        let ship = |id: &str| json!({"ball_id": id, "category_name": "Ship", "group_name": "Modular"});
        let gate = json!({"ball_id": "3", "category_name": "Celestial", "group_name": "Stargate"});
        let beacon = json!({"ball_id": "4", "category_name": "Celestial", "group_name": "Cloud"});
        let (ours, other) = (ship("1"), ship("2"));
        for (outcome, near, arrived) in [
            ("locus", vec![beacon.clone(), ours.clone(), other.clone()], true),
            ("locus", vec![other.clone(), ours.clone()], false),
            ("locus", vec![gate, other], true),
            ("locus", vec![beacon], false),
            ("broke", vec![ours.clone()], false),
            ("off_target", vec![], true),
        ] {
            let mut client = MockClient::new();
            client.push_reply("list_nearby", json!({"objects": near}));
            client.push_reply("list_nearby", json!({"objects": [ours]}));
            let status = json!({"arrival": {"outcome": outcome, "where": "destination"}});
            let failure = landing_failure(&mut client, &parse_cast_status(&status).unwrap()).await;
            assert_eq!(failure.is_none(), arrived, "{outcome}, {near:?}: {failure:?}");
            let trap = failure.is_some_and(|why| why.contains(CAUGHT_BY_OTHERS));
            assert_eq!(trap, outcome == "locus" && !arrived, "{outcome}, {near:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_cast_to_a_point_nearer_than_12_km_is_flown() {
        for (away_m, casts) in [(5_342.0, 0), (11_900.0, 0), (12_100.0, 1)] {
            let here = [500_000.0, 0.0, 0.0];
            let point = add(here, [0.0, 0.0, away_m]);
            let mut game = LeapGame::new(here, point, 40.0);
            let step = json!([{"do": "cast", "point": point, "refuel": false}]).to_string();
            let cast = parse_mission_str(&step).unwrap();
            for _ in 0..2 {
                run_mission(&mut game, &cast, &RunOptions::default()).await.unwrap();
                assert_eq!(game.casts.len(), casts, "{away_m} m");
                let left_m = norm(sub(point, game.position));
                assert!(left_m < 700.0, "{left_m:.0} m left of {away_m}");
            }
            assert_eq!(game.flown_from.len(), 1 - casts, "a second run of the step finds the ship there");
        }
    }

    const CAST_HOME: &str = r#"[{"do": "cast", "point": [82e9, 0.0, 0.0], "refuel": false}]"#;

    #[tokio::test(start_paused = true)]
    async fn a_ship_leaps_out_of_the_way_of_a_blocked_cast_and_never_commits_to_break() {
        let (here, home) = ([172.0e9, 0.0, 0.0], [82.0e9, 0.0, 0.0]);
        let cast = parse_mission_str(CAST_HOME).unwrap();
        // Something 5 km ahead hides the ship, or will once the ship has drifted 60 m further.
        // Near its edge a cast may still come through.
        for (drift_mps, edge_m, plots) in [(0.0, -2_000.0, 1), (88.0, 60.0, 2)] {
            for cover_breaks in [1.0, 0.88, 0.06] {
                let mut game = LeapGame::new(here, home, 40.0);
                game.ship.internal_k = 40.0;
                game.velocity = [0.0, drift_mps, 0.0];
                game.cover = Some((add(here, [-5_000.0, 6_000.0 + edge_m, 0.0]), 6_000.0));
                game.cover_breaks = cover_breaks;
                let report = run_mission(&mut game, &cast, &RunOptions::default()).await.unwrap();
                let what = format!("edge at {edge_m} m, {cover_breaks}");
                assert_eq!((game.casts, game.plots.len()), (vec![home], plots), "{what}");
                assert_eq!(report.steps[0].detail["legs"], 1);
                let [(_, [x, y, z])] = game.released[..] else {
                    panic!("{what}: leapt {:?}", game.released);
                };
                assert!((x - here[0]).abs() < 1_000.0 && y.hypot(z) > 20_000.0, "{what}: let go at {x}, {y}, {z}");
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_lands_beside_a_point_to_which_the_line_is_blocked_and_flies_the_rest() {
        const HERE: Vec3 = [172.0e9, 0.0, 0.0];
        const NEAR: Vec3 = [82.0e9 + 500_000.0, 0.0, 0.0];
        let home = [82.0e9, 0.0, 0.0];
        let cast = parse_mission_str(CAST_HOME).unwrap();
        let zone = |z_m: f64| AvoidZone {
            name: "Den".into(),
            solar_system_id: None,
            position: add(home, [0.0, 0.0, z_m]),
            radius_m: 5_000.0,
        };
        // Where something with this radius stands on the line, how far before its end.
        let cases = [
            ("near the point", HERE, 10_000.0, 5_000.0, vec![], 20_000.0),
            ("a wide one", HERE, 100_000.0, 30_000.0, vec![], 50_000.0),
            ("a small one near the ship", NEAR, 495_000.0, 100.0, vec![], 20_000.0),
            ("an avoid zone there", HERE, 10_000.0, 5_000.0, vec![zone(20_000.0), zone(-20_000.0)], 20_000.0),
        ];
        for (what, here, before_m, radius_m, avoid_zones, beside_m) in cases {
            let mut game = LeapGame::new(here, home, 40.0);
            game.ship.internal_k = 40.0;
            game.cover = Some((add(home, [before_m, 0.0, 0.0]), radius_m));
            let options = RunOptions { avoid_zones, ..RunOptions::default() };
            let report = run_mission(&mut game, &cast, &options).await.unwrap();
            let [landed] = game.casts[..] else { panic!("{what}: cast to {:?}", game.casts) };
            assert!((norm(sub(landed, home)) - beside_m).abs() < 1.0, "{what}: landed at {landed:?}");
            assert_eq!(landed[2].abs() > 1.0, options.avoid_zones.is_empty(), "{what}: landed at {landed:?}");
            let left_m = norm(sub(game.position, home));
            assert!(left_m < 700.0, "{what}: {left_m:.0} m left");
            assert_eq!((game.engaged.len(), &report.steps[0].detail["legs"]), (1, &json!(1)), "{what}");
        }

        // Nothing leads to a point in the middle of something, and no way there is tried.
        let mut game = LeapGame::new(HERE, home, 40.0);
        game.cover = Some((home, 80_000.0));
        let refused = run_mission(&mut game, &cast, &RunOptions::default()).await.unwrap_err();
        assert!(format!("{refused:#}").contains(CAST_UNREACHABLE), "{refused:#}");
        assert_eq!((game.plots.len(), game.position), (0, HERE));
        // Without a Leap the rest would take minutes.
        let mut game = LeapGame::new(HERE, home, 40.0);
        game.strip();
        game.cover = Some((add(home, [10_000.0, 0.0, 0.0]), 5_000.0));
        run_mission(&mut game, &cast, &RunOptions::default()).await.unwrap_err();
        assert_eq!((game.plots.len(), game.position), (0, HERE));
    }

    #[tokio::test(start_paused = true)]
    async fn a_blocked_cast_goes_by_open_space_when_the_ship_cannot_leap_out_of_the_way() {
        const HERE: Vec3 = [60.0e9, 0.0, 0.0];
        let home = [82.0e9, 0.0, 0.0];
        let ahead = |distance_m: f64| add(HERE, [distance_m, 0.0, 0.0]);
        let cast = parse_mission_str(CAST_HOME).unwrap();
        let all_round = AvoidZone {
            name: "Den".into(),
            solar_system_id: None,
            position: HERE,
            radius_m: 60_000.0,
        };
        type Change = fn(&mut LeapGame);
        let cases: [(&str, usize, Vec<AvoidZone>, Change); 4] = [
            ("no Leap", 0, vec![], LeapGame::strip),
            ("no place to go", 0, vec![all_round], |_| {}),
            ("a hot sun", 0, vec![], |game| {
                game.rock = Some((add(HERE, [0.0, 0.0, 3_000.0]), 60.0));
                (game.sun_k, game.sunny_k) = (560.0, 300.0);
            }),
            ("still in the way", 2, vec![], |game| game.cover = Some((add(HERE, [1e5, 0.0, 0.0]), 80_000.0))),
        ];
        for (why, leaps, avoid_zones, change) in cases {
            let mut game = LeapGame::new(HERE, home, 40.0);
            game.ship.internal_k = 40.0;
            game.cover = Some((ahead(5_000.0), 2_000.0));
            change(&mut game);
            let options = RunOptions { avoid_zones, ..RunOptions::default() };
            let report = run_mission(&mut game, &cast, &options).await.unwrap();
            assert_eq!((game.engaged.len(), game.casts.len(), game.casts.last()), (leaps, 2, Some(&home)), "{why}");
            assert_eq!(report.steps[0].detail["legs"], 2, "{why}");
        }

        // Under fire the ship loses no time.
        let mut game = LeapGame::new(HERE, home, 40.0);
        game.ship.internal_k = 40.0;
        game.cover = Some((ahead(5_000.0), 2_000.0));
        game.hits = vec![(0.1, 300.0)];
        run_mission(&mut game, &cast, &RunOptions::default()).await.unwrap_err();
        assert_eq!((game.engaged.len(), game.casts.len()), (0, 1));

        // Too little fuel for two casts and an escape: the ship stays where it is.
        let mut game = LeapGame::new(HERE, home, 40.0);
        game.strip();
        game.cover = Some((ahead(5_000.0), 2_000.0));
        game.fuel_kg = 500.0;
        let refused = run_mission(&mut game, &cast, &RunOptions::default()).await.unwrap_err();
        assert!(refused.is::<NoWay>() && format!("{refused:#}").contains("escape reserve"), "{refused:#}");
        assert_eq!((game.plots.len(), game.position), (0, HERE));
        // Going home needs no reserve.
        let options = RunOptions { exempt_from_bingo: true, ..RunOptions::default() };
        run_mission(&mut game, &cast, &options).await.unwrap();
        assert_eq!(game.position, home);

        const COLD: Vec3 = [172.0e9, 0.0, 0.0];
        let in_the_cold = |cover| {
            let mut game = LeapGame::new(COLD, home, 40.0);
            (game.ship.internal_k, game.cover) = (40.0, Some(cover));
            game
        };
        // A way aside takes minutes when the Leap is offline, also where the sun leaves time for it.
        let mut game = in_the_cold((add(COLD, [-5_000.0, 0.0, 0.0]), 2_000.0));
        let module = |(id, name)| json!({"module_id": id, "type_name": name, "online": id != 102});
        let modules = [(102, "Leap"), (103, "Leap Twin Booster"), (104, "Leap Twin Booster")].map(module);
        game.mock.set_default("list_modules", json!({"modules": modules}));
        game.mock.set_default("list_abilities", json!({"ship_powered": true, "modules": []}));
        run_mission(&mut game, &cast, &RunOptions::default()).await.unwrap();
        assert_eq!((game.flown_from.len(), game.casts.len()), (0, 2));
        // A way that is still blocked from open space, wherever that is, is given up.
        let mut game = in_the_cold((home, 1.0e13));
        let refused = run_mission(&mut game, &cast, &RunOptions::default()).await.unwrap_err();
        assert!(format!("{refused:#}").contains(CAST_WAY_BLOCKED), "{refused:#}");
        assert_eq!((game.engaged.len(), game.casts.len()), (2, 1));
    }

    #[tokio::test(start_paused = true)]
    async fn no_step_goes_into_an_avoid_zone_of_this_system_but_the_way_home_does() {
        let den = [900_000.0, 0.0, 0.0];
        let to_den = r#""point": [900000.0, 0.0, 0.0]"#;
        for (step, from_m, more) in [
            ("travel", 400_000.0, to_den.to_owned()),
            ("travel", 8_000.0, to_den.to_owned()),
            ("route", 8_000.0, to_den.to_owned()),
            ("cast", 400_000.0, format!(r#"{to_den}, "refuel": false"#)),
            ("wreck_round", 90_000.0, format!(r#""lookouts": [{{{to_den}, "beacons": []}}]"#)),
        ] {
            let here = [900_000.0 - from_m, 0.0, 0.0];
            for (system, home, goes) in
                [(30_000_001, false, false), (30_000_001, true, true), (30_000_002, false, true)]
            {
                let zone = AvoidZone {
                    name: "Den".into(),
                    solar_system_id: Some(system),
                    position: add(den, [0.0, 30_000.0, 0.0]),
                    radius_m: 35_000.0,
                };
                let options =
                    RunOptions { avoid_zones: vec![zone], exempt_from_bingo: home, ..RunOptions::default() };
                let steps = parse_mission_str(&format!(r#"[{{"do": "{step}", {more}}}]"#)).unwrap();
                let mut game = LeapGame::new(here, den, 40.0);
                let ended = Box::pin(run_mission(&mut game, &steps, &options)).await;
                if goes {
                    ended.unwrap();
                    let left_m = norm(sub(den, game.position));
                    assert!(left_m < 2_100.0, "{step} ended {left_m:.0} m from its destination");
                } else {
                    let why = format!("{:#}", ended.unwrap_err());
                    assert!(why.contains("30.0 km from local avoid zone \"Den\""), "{step}: {why}");
                    assert_eq!((game.position, game.casts.len()), (here, 0), "{step}");
                }
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_jump_takes_one_flight_after_the_leap_and_ends_with_the_ship_in_the_next_system() {
        let gate = [500_000.0, 0.0, 0.0];
        let mut game = LeapGame::new([500_000.0, 0.0, 76_200.0], gate, 140.0);
        game.gate = Some((gate, 18_200.0));
        let jump = parse_mission_str(r#"[{"do": "jump", "gate_to": "SYS-B"}]"#).unwrap();
        run_mission(&mut game, &jump, &RunOptions::default()).await.unwrap();
        assert_eq!((game.engaged.len(), game.flown_from.len()), (1, 2), "one Leap, one flight more");
        assert_eq!(game.jump_stage(), 3, "ended {:.1} s after the order", game.time_s - game.jumped_s.unwrap());
    }

    #[cfg(unix)]
    const CLEAR: &str = r#"echo {"kind":"clear"}"#;

    /// Jumps through a gate whose ball has this radius and is so far away, with a detour hook that runs `hook`.
    #[cfg(unix)]
    async fn jump_with(
        hook: &str,
        radius_m: f64,
        away_m: f64,
        set: impl FnOnce(&mut LeapGame, &mut RunOptions),
    ) -> LeapGame {
        let gate = [500_000.0, 0.0, 0.0];
        let mut game = LeapGame::new(add(gate, [0.0, 0.0, radius_m + away_m]), gate, 140.0);
        game.gate = Some((gate, radius_m));
        let detour_hook = Some(WaypointDetourHook::parse_spec(hook).unwrap());
        let mut options = RunOptions { detour_hook, ..RunOptions::default() };
        set(&mut game, &mut options);
        let jump = parse_mission_str(r#"[{"do": "jump", "gate_to": "SYS-B"}]"#).unwrap();
        run_mission(&mut game, &jump, &options).await.unwrap();
        assert_eq!((game.engaged.len(), game.jump_stage()), (1, 3), "{away_m} m from a ball of {radius_m} m");
        game
    }

    #[cfg(unix)]
    #[tokio::test(start_paused = true)]
    async fn a_leap_to_a_gate_passes_beside_its_ball_and_the_ship_jumps_while_it_coasts() {
        for radius_m in [18_200.0, 6_000.0] {
            for away_m in [14_000.0, 76_000.0, 330_000.0] {
                let game = jump_with(CLEAR, radius_m, away_m, |_, _| ()).await;
                let case = format!("{away_m} m from a ball of {radius_m} m");
                assert_eq!(game.flown_from.len(), 1, "{case}: only the flight that turns the ship");
                let after_s = game.jumped_s.unwrap() - game.released[0].0;
                assert!(after_s < 12.0, "{case}: jumped {after_s:.1} s after the Leap");
                assert!((1_950.0..2_450.0).contains(&game.closest_m), "{case}: passed at {:.0} m", game.closest_m);
            }
        }
    }

    #[cfg(unix)]
    #[tokio::test(start_paused = true)]
    async fn a_leap_that_runs_far_past_the_gate_never_comes_nearer_and_the_ship_flies_back() {
        for order_s in [0.5, 1.2, 2.5] {
            let game = jump_with(CLEAR, 18_200.0, 76_000.0, |game, _| game.order_s = order_s).await;
            assert!(game.closest_m > 1_950.0, "let go after {order_s} s: passed at {:.0} m", game.closest_m);
        }
    }

    #[cfg(unix)]
    #[tokio::test(start_paused = true)]
    async fn a_leap_ends_short_of_a_gate_when_the_ship_cannot_go_or_stay_beside_it() {
        let gate = [500_000.0, 0.0, 0.0];
        let dir = tempfile::tempdir().unwrap();
        // The way beside the gate leads to a place some 20 km aside, the straight one does not.
        let hook = dir.path().join("hook.sh");
        let script = r#"case "$(cat)" in *'"to":[51'*) echo '{"kind":"shut"}';; *) echo '{"kind":"clear"}';; esac"#;
        std::fs::write(&hook, script).unwrap();
        let only_straight = format!("sh {}", hook.display());
        let beside = add(gate, [20_200.0, 0.0, 4_000.0]);
        let zone = AvoidZone { name: "Den".into(), solar_system_id: None, position: beside, radius_m: 9_000.0 };
        let still = |name, out_m| (name, add(beside, [out_m, 0.0, 0.0]), [0.0; 3]);
        let players = vec![still("First", 4_500.0), still("Second", 5_000.0)];
        for (case, hook, zones, players) in [
            ("the way is not clear", only_straight.as_str(), vec![], vec![]),
            ("the hook does not answer", "false", vec![], vec![]),
            ("the place is one to avoid", CLEAR, vec![zone], vec![]),
            ("players are beside the place", CLEAR, vec![], players),
        ] {
            let game = jump_with(hook, 18_200.0, 76_000.0, |game, options| {
                (game.players, options.avoid_zones) = (players, zones);
            })
            .await;
            assert_eq!(game.flown_from.len(), 2, "{case}: one flight more after the Leap");
            let (rest_at, from) = game.flown_from[1];
            let short_m = norm(sub(from, gate)) - 18_200.0;
            assert!((3_000.0..6_000.0).contains(&short_m), "{case}: the Leap ended {short_m:.0} m from the gate");
            let rest_s = game.jumped_s.unwrap() - rest_at;
            assert!(rest_s < 32.0, "{case}: {rest_s:.0} s for the rest of the way");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_jump_waits_for_the_system_behind_the_gate_and_steps_aside_for_a_group() {
        let (here, gate) = ([500_000.0, 0.0, 20_200.0], [500_000.0, 0.0, 0.0]);
        let jump = parse_mission_str(r#"[{"do": "jump", "gate_to": "SYS-B"}]"#).unwrap();
        // Three ships, which are too near only when the second order has been refused, after 16 s.
        let come = [("First", 334_000.0), ("Second", 334_500.0), ("Third", 335_000.0)]
            .map(|(name, away_m)| (name, add(here, [away_m, 0.0, 0.0]), [-20_000.0, 0.0, 0.0]));
        // How long each order is held until it is refused, who comes, how many orders there are, and how it ends.
        for (holds_s, players, orders, ends) in [
            (vec![8.0, 6.6, 0.1], vec![], 4, None),
            (vec![8.0; 2], come.to_vec(), 3, None),
            (vec![8.0; 40], vec![], 23, Some("SystemCheck_JumpFailed_Loading")),
        ] {
            let mut game = LeapGame::new(here, gate, 0.0);
            game.gate = Some((gate, 18_200.0));
            (game.gate_loads_s, game.players) = (holds_s.into(), players);
            let done = run_mission(&mut game, &jump, &RunOptions::default()).await;
            // It leaves for the group before the last order.
            let left_s = game.engaged.first().map(|leap| leap.0);
            assert_eq!(left_s.is_none(), game.players.is_empty());
            assert!(left_s.is_none_or(|s| s > 16.0 && s < game.jumped_s.unwrap()), "{left_s:?}");
            assert_eq!(game.calls["jump"], orders, "{ends:?} at {:.1} s", game.time_s);
            assert_eq!(game.jump_stage(), if ends.is_none() { 3 } else { 0 });
            match ends {
                // The last order comes 2 s after the one that was refused at once.
                None => assert!(done.is_ok() && game.jumped_s.unwrap() > 16.6, "{:?}", game.jumped_s),
                Some(why) => {
                    let err = format!("{:#}", done.unwrap_err());
                    assert!(err.contains(why), "{err}");
                }
            }
        }
    }

    #[tokio::test]
    async fn refuses_flight_when_player_is_within_25km() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        client.set_default(
            "list_ships",
            json!({"ships": [{"ball_id": "other-1", "npc": false, "pilot_name": "NearbyPilot", "distance": 12_000.0}]}),
        );

        let steps = parse_mission_str(r#"[{"do": "shade"}]"#).unwrap();
        let err = run_mission(&mut client, &steps, &RunOptions::default())
            .await
            .unwrap_err();
        assert!(format!("{err:#}").contains("NearbyPilot"));
        assert!(!client.history().iter().any(|c| c.command == "fly_to"));
    }

    #[tokio::test]
    async fn aborts_and_stops_when_ship_is_targeted_mid_flight() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        // Preflight is clear; first inflight poll reports an attacker.
        client.push_reply("list_ships", json!({"ships": []}));
        client.set_default(
            "list_ships",
            json!({"ships": [{"ball_id": "att-1", "npc": true, "type_name": "Raider", "distance": 18_000.0, "targeting_me": true}]}),
        );

        let steps = parse_mission_str(r#"[{"do": "shade"}]"#).unwrap();
        let err = run_mission(
            &mut client,
            &steps,
            &RunOptions {
                poll_interval: Duration::ZERO,
                ..RunOptions::default()
            },
        )
        .await
        .unwrap_err();
        assert!(format!("{err:#}").contains("aborted flight for safety"));
        assert!(client.history().iter().any(|c| c.command == "stop"));
    }

    #[tokio::test]
    async fn recharge_waits_until_target_mj_and_route_flies_to_point() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        client.set_default(
            "get_temperature",
            json!({"external": 90.0, "internal": 120.0, "overheat_at": 500.0}),
        );
        // Preflight reads 120 MJ, first recharge poll 150 MJ, second poll 210 MJ.
        client.push_reply(
            "get_vitals",
            json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 120.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
        );
        client.push_reply(
            "get_vitals",
            json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 150.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
        );
        client.set_default(
            "get_vitals",
            json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 210.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
        );

        let steps = parse_mission_str(
            r#"[
                {"do": "route", "point": [10500.0, 200.0, 0.0], "gap": 40},
                {"do": "recharge", "to": 200}
            ]"#,
        )
        .unwrap();

        let report = run_mission(
            &mut client,
            &steps,
            &RunOptions {
                poll_interval: Duration::ZERO,
                ..RunOptions::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(report.steps.len(), 2);
        assert_eq!(report.steps[1].detail["capacitor_mj"], json!(210.0));
    }

    #[tokio::test(start_paused = true)]
    async fn take_nearby_goes_on_until_as_many_pieces_are_aboard_as_asked_for() {
        const FULL: &str = "message:NotEnoughCargoSpace: 21.00 cargo units would be required to complete this operation.";
        const GONE: &str = "it was gone, and the hold had gained nothing";
        let here = [2.0e12, 0.0, 0.0];
        for (ids, count, room, tries, taken, left) in [
            (vec![THEIRS, "one", "two", "three"], 2, f64::INFINITY, 3, 2, None),
            (vec!["one", "two", "three"], 3, 3.0, 2, 1, Some(FULL)),
            (vec![THEIRS], 1, f64::INFINITY, 1, 0, Some(GONE)),
        ] {
            let mut game = LeapGame::new(here, [0.0; 3], 0.0);
            let beside = add(here, [0.0, 0.0, 800.0]);
            game.loose = ids.iter().map(|id| ((*id).to_owned(), 3.0, beside)).collect();
            game.ore_room = room;
            let step = json!([{"do": "take_nearby", "type": "Silicate Ore", "count": count}]).to_string();
            let done = run_mission(&mut game, &parse_mission_str(&step).unwrap(), &RunOptions::default()).await;
            assert_eq!((game.taken.len(), game.aboard), (tries, 3.0 * f64::from(taken)), "{ids:?}");
            if taken == 0 {
                let err = format!("{:#}", done.unwrap_err());
                assert!(err.contains(&format!("took no \"Silicate Ore\": {GONE}")), "{err}");
            } else {
                let all = json!({"type": "Silicate Ore", "taken": taken, "units": game.aboard, "left": left});
                assert_eq!(done.unwrap().steps[0].detail, all);
            }
        }
    }

    #[tokio::test]
    async fn take_and_loot_nearby_resolve_objects_and_call_commands() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        client.set_default(
            "get_temperature",
            json!({"external": 85.0, "internal": 110.0, "overheat_at": 500.0}),
        );
        client.set_default(
            "list_nearby",
            json!({
                "objects": [
                    {"ball_id": "loose-1", "type_name": "Salvage Crate", "distance": 900.0},
                    {"ball_id": "box-1", "group_name": "Spawn Container", "type_name": "C-Container", "distance": 1200.0}
                ]
            }),
        );
        // The crate is gone when it is aboard.
        client.push_reply("get_direction", json!({"distance": 900.0}));
        let gone = gmind_client::GameError::new(-32000, "game_error", "No object loose-1 near your ship");
        client.push_error("get_direction", gone);
        client.set_default("get_direction", json!({"distance": 900.0}));
        client.push_reply("list_cargo", json!({"items": []}));
        client.set_default("list_cargo", json!({"items": [{"type_name": "Salvage Crate", "quantity": 1.0}]}));
        client.set_default("take", json!({"ok": true}));
        client.set_default("loot", json!({"ok": true}));

        let steps = parse_mission_str(
            r#"[
                {"do": "take_nearby", "type": "Salvage Crate", "count": 1},
                {"do": "loot_nearby", "type": "C-Container"}
            ]"#,
        )
        .unwrap();

        let report = run_mission(
            &mut client,
            &steps,
            &RunOptions {
                poll_interval: Duration::ZERO,
                ..RunOptions::default()
            },
        )
        .await
        .unwrap();
        let took = &report.steps[0].detail;
        assert_eq!((&took["taken"], &took["units"], &took["left"]), (&json!(1), &json!(1.0), &Value::Null));
        assert_eq!(report.steps[1].detail["looted"], json!(1));
        assert!(client.history().iter().any(|c| c.command == "take"));
        assert!(client.history().iter().any(|c| c.command == "loot"));
    }

    #[tokio::test]
    async fn certified_cast_and_jump_succeed_and_unsafe_sunlit_cast_is_rejected() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        client.set_default(
            "get_temperature",
            json!({"external": 80.0, "internal": 110.0, "overheat_at": 500.0}),
        );
        client.set_default(
            "list_overview",
            json!({"objects": [{"ball_id": "gate-1", "item_id": 60000001, "group_name": "Stargate", "name": "Stargate (SYS-B)", "distance": 500_000.0}]}),
        );
        client.set_default(
            "get_cast_quote",
            json!({"castable": true, "arrival": 0.99, "landing_spread": 2_000.0, "external_k": 80.0}),
        );
        client.set_default("list_cargo", json!({"items": [{"type_name": "Thermal Salve", "quantity": 8.0}]}));
        client.set_default("cast_plot", json!({"ok": true}));
        client.set_default("cast_commit", json!({"ok": true}));
        client.push_reply("get_cast_status", json!({"plotted": true, "aligned": true}));
        client.set_default("get_cast_status", json!({"plotted": false, "charging": false, "phase": {"name": "landing", "left_s": 0.0}}));
        client.set_default("get_direction", json!({"distance": 1_200.0}));
        client.set_default("jump", json!({"ok": true}));

        let steps = parse_mission_str(
            r#"[
                {"do": "cast", "gate_to": "SYS-B"},
                {"do": "jump", "gate_to": "SYS-B"}
            ]"#,
        )
        .unwrap();
        let report = run_mission(
            &mut client,
            &steps,
            &RunOptions {
                poll_interval: Duration::ZERO,
                ..RunOptions::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(report.steps.len(), 2);
        assert!(client.history().iter().any(|c| c.command == "cast_commit"));
        assert!(client.history().iter().any(|c| c.command == "jump"));

        // Zero salves into a hot sunlit landing (650 K) must be rejected by ghost-world certifier.
        let mut hot_client = MockClient::new();
        seed_safe_space(&mut hot_client);
        hot_client.set_default(
            "get_temperature",
            json!({"external": 80.0, "internal": 110.0, "overheat_at": 500.0}),
        );
        hot_client.set_default(
            "list_overview",
            json!({"objects": [{"ball_id": "gate-1", "item_id": 60000001, "group_name": "Stargate", "name": "Stargate (HOT-SYS)", "distance": 500_000.0}]}),
        );
        hot_client.set_default(
            "get_cast_quote",
            json!({"castable": true, "arrival": 0.99, "landing_spread": 5_000.0, "external_k": 650.0}),
        );
        hot_client.set_default("list_cargo", json!({"items": []}));
        let hot_steps = parse_mission_str(r#"[{"do": "cast", "gate_to": "HOT-SYS"}]"#).unwrap();
        let err = run_mission(
            &mut hot_client,
            &hot_steps,
            &RunOptions {
                poll_interval: Duration::ZERO,
                ..RunOptions::default()
            },
        )
        .await
        .unwrap_err();
        assert!(
            format!("{err:#}").contains("ghost-world safety certifier"),
            "expected ghost-world certifier refusal, got: {err:#}"
        );
        assert!(!hot_client.history().iter().any(|c| c.command == "cast_commit"));
    }

    #[tokio::test]
    async fn harvest_and_craft_resolve_modules_by_type_and_complete() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        client.set_default(
            "get_temperature",
            json!({"external": 85.0, "internal": 110.0, "overheat_at": 500.0}),
        );
        client.set_default(
            "list_modules",
            json!({
                "modules": [
                    {"module_id": 3, "type_name": "Cutting Laser", "group_name": "Mining Laser", "online": true},
                    {"module_id": 7, "type_name": "Emergency Printer", "group_name": "Printer", "online": true}
                ]
            }),
        );
        client.set_default(
            "list_nearby",
            json!({"objects": [{"ball_id": "rock-9", "category_name": "Asteroid", "type_name": "Bone", "distance": 800.0}]}),
        );
        client.set_default("get_direction", json!({"distance": 800.0}));
        client.set_default("start_mining", json!({"ok": true}));
        client.set_default("stop_mining", json!({"ok": true}));
        client.push_reply("list_cargo", json!({"items": []}));
        client.set_default("list_cargo", json!({"items": [{"type_name": "Lampblack", "quantity": 2.0}]}));
        client.push_reply("list_industry", json!({"modules": [{"module_id": 7, "job": {"state": "idle"}}]}));
        client.set_default("start_job", json!({"ok": true}));
        client.set_default("list_industry", json!({"modules": [{"module_id": 7, "job": {"state": "ready"}}]}));
        client.set_default("collect_output", json!({"items": [{"type_name": "Thermal Salve", "quantity": 1.0}]}));

        let steps = parse_mission_str(
            r#"[
                {"do": "harvest", "kind": "Bone", "stock": 1000, "yields": {"Lampblack": 800}, "max_cuts": 2, "cut_s": 1},
                {"do": "craft", "module": "Emergency Printer", "recipe_id": 68, "runs": 1, "keep": ["Platinoids"]}
            ]"#,
        )
        .unwrap();
        let stacks = json!([{"item_id": 5, "type_name": "Platinoids"}, {"item_id": 6, "type_name": "Lampblack"}]);
        let recipe = json!({"recipe_id": 68, "inputs_per_run": [{"name": "Any", "stacks": stacks}]});
        client.set_default("list_recipes", json!({"recipes": [recipe]}));
        let report = run_mission(
            &mut client,
            &steps,
            &RunOptions {
                poll_interval: Duration::ZERO,
                ..RunOptions::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(report.steps[0].detail["cuts"], json!(1));
        assert_eq!(report.steps[0].detail["gained_stock"], json!(1600.0));
        assert!(client.history().iter().any(|c| c.command == "start_mining"));
        assert!(client.history().iter().any(|c| c.command == "stop_mining"));
        assert!(client.history().iter().any(|c| c.command == "start_job" && c.arguments["item_ids"] == json!([6])));
        assert!(client.history().iter().any(|c| c.command == "collect_output"));
    }

    #[tokio::test]
    async fn inflight_threat_executes_ghost_world_shade_backup_and_salve() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        // Sunlit ship with rising heat and a Thermal Salve in cargo; after backup fly_to, enters shade.
        client.push_reply(
            "get_temperature",
            json!({"external": 620.0, "internal": 200.0, "overheat_at": 500.0}),
        );
        client.push_reply(
            "get_temperature",
            json!({"external": 620.0, "internal": 470.0, "overheat_at": 500.0}),
        );
        client.set_default(
            "get_temperature",
            json!({"external": 80.0, "internal": 180.0, "overheat_at": 500.0}),
        );
        client.set_default(
            "get_shell_status",
            json!({"shell_points": 5.0, "shell_points_cap": 100.0, "heat_grace": 0.85}),
        );
        client.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 9001, "type_name": "Thermal Salve", "quantity": 4.0}]}),
        );
        client.set_default("use_item", json!({"ok": true}));

        let steps = parse_mission_str(r#"[{"do": "wait", "seconds": 5}]"#).unwrap();
        let err = run_mission(
            &mut client,
            &steps,
            &RunOptions {
                poll_interval: Duration::ZERO,
                auto_escape: true,
                auto_resume: false,
                ..RunOptions::default()
            },
        )
        .await
        .unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("executed ghost-world backup"), "got: {msg}");
        assert!(msg.contains("shaded=true"), "got: {msg}");
        assert!(
            client.history().iter().any(|c| c.command == "fly_to"),
            "backup should fly to shade occluder"
        );
        assert!(
            client.history().iter().any(|c| c.command == "stop"),
            "backup should stop after reaching shade"
        );
    }

    #[tokio::test]
    async fn stop_only_option_skips_backup_escape_and_stops_immediately() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        client.push_reply("list_ships", json!({"ships": []}));
        client.set_default(
            "list_ships",
            json!({"ships": [{"ball_id": "att-1", "npc": true, "type_name": "Raider", "distance": 15_000.0, "targeting_me": true}]}),
        );

        let steps = parse_mission_str(r#"[{"do": "wait", "seconds": 5}]"#).unwrap();
        let err = run_mission(
            &mut client,
            &steps,
            &RunOptions {
                poll_interval: Duration::ZERO,
                auto_escape: false,
                ..RunOptions::default()
            },
        )
        .await
        .unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("aborted during wait"), "got: {msg}");
        assert!(!msg.contains("executed ghost-world backup"), "got: {msg}");
        assert!(!client.history().iter().any(|c| c.command == "fly_to"));
        assert!(client.history().iter().any(|c| c.command == "stop"));
    }

    #[tokio::test]
    async fn shade_uses_exact_collision_hull_geometry_via_ghost_world_shadow() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        // Provide a real collision box via `get_collision_shapes` (1000 m ahead along +X, half-size 200 m).
        client.set_default(
            "get_collision_shapes",
            json!({
                "objects": [{
                    "ball_id": "ast-1",
                    "type_name": "Silicate Asteroid",
                    "spheres": [],
                    "boxes": [[[1000.0, 0.0, 0.0], [200.0, 0.0, 0.0], [0.0, 200.0, 0.0], [0.0, 0.0, 200.0]]],
                    "faces": []
                }]
            }),
        );
        let geom = compute_anti_sun_shade_point(&mut client, "ast-1", 60.0)
            .await
            .unwrap();
        assert!(geom.exact_hull, "expected exact mesh-hull shade point via ghost_world::shadow");
        // Sun is at [0,0,0], ship at [10000,0,0], box spans X=[10800..11200] -> umbra sits past X=11200.
        assert!(geom.shade_point[0] > 11_200.0, "got {:?}", geom.shade_point);
    }

    #[tokio::test]
    async fn leap_assisted_escape_and_psf_snapshot_telemetry_replay_zero_diff() {
        let dir = tempfile::tempdir().unwrap();
        let log_path = dir.path().join("watch.ndjson");
        let sink = LogSink::spawn(&log_path, "gmind-test").unwrap();

        let mut raw_client = MockClient::new();
        raw_client.set_holds_lease(true);
        seed_safe_space(&mut raw_client);
        // Far occluder 20 km away -> triggers Leap-assisted Shade escape when sunlit and overheating!
        raw_client.set_default(
            "list_nearby",
            json!({
                "objects": [
                    {"ball_id": "far-rock", "category_name": "Asteroid", "type_name": "Silicate", "distance": 20_000.0}
                ]
            }),
        );
        raw_client.set_default(
            "get_direction",
            json!({"direction": [1.0, 0.0, 0.0], "centre_distance": 20_300.0, "distance": 20_000.0}),
        );
        raw_client.set_default(
            "list_abilities",
            json!({"abilities": [{"name": "Leap", "module_id": 42, "available": true}]}),
        );
        raw_client.set_default("activate_module", json!({"ok": true}));
        raw_client.set_default("deactivate_module", json!({"ok": true}));
        raw_client.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
        raw_client.set_default("get_cast_status", json!({"plotted": false}));
        raw_client.set_default(
            "get_temperature",
            json!({"external": 80.0, "internal": 150.0, "overheat_at": 500.0}),
        );
        raw_client.set_default(
            "get_flight_input",
            json!({"forward": [1.0, 0.0, 0.0], "guided": {"flight": null}}),
        );

        let mut client = crate::telemetry::LoggingClient::new(raw_client, sink.clone());
        let hot_snap = SafetySnapshot {
            in_space: true,
            ship_ball_id: Some("self-1".into()),
            ship_name: "Scout".into(),
            ship_type: "Reflex".into(),
            solar_system_id: 100,
            position: Some([10_000.0, 0.0, 0.0]),
            speed: 0.0,
            max_speed: None,
            external_k: 650.0,
            internal_k: 480.0,
            overheat_at_k: 500.0,
            shell_points: 8.0,
            shell_points_cap: 100.0,
            heat_grace: 0.85,
            heat_triggered: false,
            heat_immune: false,
            strain_grace: 0.0,
            strain_armed: false,
            strain_triggered: false,
            corruption_grace: 0.0,
            corruption_armed: false,
            corruption_triggered: false,
            corruption_immune: false,
            hull_hp: 2000.0,
            hull_damage: 0.0,
            capacitor: 220.0,
            capacitor_capacity: 250.0,
            fuel: Some(400.0),
            danger: None,
            stranded: false,
            nearby_players: Vec::new(),
            all_players: Vec::new(),
            raider: None,
            aggressors: Vec::new(),
        };

        let opts = RunOptions {
            poll_interval: Duration::ZERO,
            lease_renew_interval: Duration::ZERO,
            log: Some(sink),
            ..RunOptions::default()
        };
        let exec = execute_backup_plan(&mut client, &hot_snap, &opts)
            .await
            .unwrap();
        assert!(exec.reached_shade);
        assert!(exec.leap_used, "expected Leap module activation on 20 km escape");

        let inner = client.into_inner();
        let cmds: Vec<&str> = inner.history().iter().map(|c| c.command.as_str()).collect();
        let pos_fly = cmds.iter().position(|&c| c == "fly_to").unwrap();
        let pos_act = cmds.iter().position(|&c| c == "activate_module").unwrap();
        let pos_deact = cmds.iter().position(|&c| c == "deactivate_module").unwrap();
        assert!(pos_fly < pos_act && pos_act < pos_deact, "cmds: {cmds:?}");
        drop(opts);

        // Wait briefly for LogSink writer thread to flush and replay via ghost_world::decision_replay!
        for _ in 0..100 {
            let text = std::fs::read_to_string(&log_path).unwrap_or_default();
            if text.contains("psf_snapshot") {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let summary = ghost_world::decision_replay::replay_log_files(&[log_path], None).unwrap();
        assert_eq!(summary.total_snapshots, 1);
        assert_eq!(summary.exact, 1);
        assert_eq!(summary.loosening, 0);
        assert_eq!(summary.tightening, 0);
    }

    #[tokio::test]
    async fn guard_auto_resumes_interrupted_step_after_heat_escape_and_cooldown() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        // Preflight is cool; first wait poll spikes sunlit heat (opening Contact 1 Heat),
        // backup flies into shade (80 K, 160 K), chain closes, and step auto-resumes to finish!
        client.push_reply(
            "get_temperature",
            json!({"external": 620.0, "internal": 200.0, "overheat_at": 500.0}),
        );
        client.push_reply(
            "get_temperature",
            json!({"external": 620.0, "internal": 475.0, "overheat_at": 500.0}),
        );
        client.set_default(
            "get_temperature",
            json!({"external": 80.0, "internal": 160.0, "overheat_at": 500.0}),
        );
        client.push_reply(
            "get_shell_status",
            json!({"shell_points": 4.0, "shell_points_cap": 100.0, "effects": [{"key": "heat", "grace": 0.0}]}),
        );
        client.push_reply(
            "get_shell_status",
            json!({"shell_points": 4.0, "shell_points_cap": 100.0, "effects": [{"key": "heat", "grace": 0.92}]}),
        );
        client.set_default(
            "get_shell_status",
            json!({"shell_points": 4.0, "shell_points_cap": 100.0, "effects": [{"key": "heat", "grace": 0.0}]}),
        );

        let steps = parse_mission_str(r#"[{"do": "wait", "seconds": 1}]"#).unwrap();
        let report = run_mission(
            &mut client,
            &steps,
            &RunOptions {
                poll_interval: Duration::from_millis(500),
                auto_escape: true,
                auto_resume: true,
                ..RunOptions::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(report.steps.len(), 1);
        assert_eq!(report.steps[0].detail["guard_resumes"], json!(1));
        assert!(client.history().iter().any(|c| c.command == "fly_to"));
    }

    #[tokio::test]
    async fn guard_casts_away_and_drops_mission_without_resuming_on_raider_attack() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        // No nearby rocks for shade cover, no Leap fitted, casting gear fitted, raider attacks mid-wait.
        client.set_default("list_nearby", json!({"objects": []}));
        client.set_default(
            "list_abilities",
            json!({"ship_powered": true, "modules": []}),
        );
        client.set_default(
            "list_modules",
            json!({
                "modules": [
                    {"module_id": 1001, "type_name": "Torchlighter", "online": true},
                    {"module_id": 1002, "type_name": "Cast Torch", "online": true}
                ]
            }),
        );
        client.set_default(
            "get_cast_quote",
            json!({"castable": true, "arrival": 1.0, "landing_spread": 50_000.0, "fuel_short": false}),
        );
        client.set_default("cast_plot", json!({"ok": true}));
        client.set_default("cast_commit", json!({"ok": true}));
        client.push_reply(
            "get_cast_status",
            json!({"arrival": null, "charging": false, "phase": null, "plot": null}),
        );
        client.push_reply(
            "get_cast_status",
            json!({"arrival": null, "charging": false, "phase": null, "plot": {"aligned": true, "off_rad": 0.0001}}),
        );
        client.set_default(
            "get_cast_status",
            json!({"arrival": {"outcome": "arrived"}, "charging": false, "phase": null, "plot": null}),
        );
        // Preflight clean; first wait poll has an attacking raider -> Hit/Company drops mission.
        client.push_reply("list_ships", json!({"ships": []}));
        client.set_default(
            "list_ships",
            json!({
                "ships": [
                    {"ball_id": "raider-1", "name": "Raider", "npc": true, "distance": 9_000.0, "targeting_me": true, "attacking_me": true}
                ]
            }),
        );

        let steps = parse_mission_str(r#"[{"do": "wait", "seconds": 2}]"#).unwrap();
        let err = run_mission(
            &mut client,
            &steps,
            &RunOptions {
                poll_interval: Duration::from_millis(500),
                auto_escape: true,
                auto_resume: true,
                ..RunOptions::default()
            },
        )
        .await
        .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("CastToColdSpace"), "expected cast escape in error: {msg}");
        assert!(client.history().iter().any(|c| c.command == "cast_commit"));
    }

    #[tokio::test]
    async fn install_exterior_prefers_spot_adjacent_to_online_module() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        client.set_default(
            "list_cargo",
            json!({"items": [{"item_id": "item-boost", "type_name": "Leap Booster", "quantity": 1}]}),
        );
        client.set_default(
            "list_modules",
            json!({
                "modules": [
                    {"module_id": "m-online", "type_name": "Leap", "online": true, "placement": {"section_id": 2, "level": 1, "x": 5, "y": 5}}
                ]
            }),
        );
        client.set_default(
            "list_exterior_spots",
            json!({
                "spots": [
                    {"section_id": 1, "facing": "aft", "level": 0, "quarter_turns": 0, "x": 0, "y": 0},
                    {"section_id": 2, "facing": "aft", "level": 1, "quarter_turns": 0, "x": 6, "y": 5}
                ]
            }),
        );
        client.set_default("install_exterior_module", json!({"ok": true}));
        client.set_default("show_info", json!({"title": "Leap Booster", "attributes": []}));

        let steps =
            parse_mission_str(r#"[{"do": "install_exterior", "type": "Leap Booster", "facing": "aft"}]"#)
                .unwrap();
        let report = run_mission(&mut client, &steps, &RunOptions::default())
            .await
            .unwrap();
        assert_eq!(report.steps[0].detail["spot"]["section_id"], json!(2));
        assert_eq!(report.steps[0].detail["spot"]["x"], json!(6));
    }

    #[tokio::test]
    async fn call_collect_output_with_no_active_job_is_clean_noop() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        client.push_error(
            "collect_output",
            gmind_client::GameError::new(
                -32000,
                "NoJob",
                "The facility has no job: start_job first",
            ),
        );
        let steps = parse_mission_str(
            r#"[{"do": "call", "command": "collect_output", "arguments": {"module_id": 7}}]"#,
        )
        .unwrap();
        let report = run_mission(
            &mut client,
            &steps,
            &RunOptions {
                allow_raw_call: true,
                poll_interval: Duration::ZERO,
                ..RunOptions::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(report.steps[0].detail["skipped"], json!(true));
    }

    #[tokio::test]
    async fn execute_cast_handles_live_nested_plot_aligned_pending_commit_and_beats_heartbeat() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        client.set_default(
            "get_vitals",
            json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": 1490.0, "fuel_capacity": 1498.4}),
        );
        client.set_default("list_cargo", json!({"items": []}));
        client.set_default(
            "get_cast_quote",
            json!({"castable": true, "arrival": 1.0, "landing_spread": 50_000.0, "external_k": 2.7}),
        );
        client.set_default("cast_plot", json!({"aligning": true}));
        client.set_default("cast_commit", json!({"pending": true}));
        // Real live Stillness get_cast_status sequence (no top-level "plotted" or "aligned" keys):
        client.push_reply(
            "get_cast_status",
            json!({"arrival": null, "charging": false, "phase": null, "plot": {"aligned": false, "off_rad": 1.12}}),
        );
        client.push_reply(
            "get_cast_status",
            json!({"arrival": null, "charging": false, "phase": null, "plot": {"aligned": true, "off_rad": 5.7e-6}}),
        );
        client.push_reply(
            "get_cast_status",
            json!({"arrival": null, "charging": true, "phase": {"name": "charge", "left_s": 10.0}, "plot": {"aligned": true}}),
        );
        client.set_default(
            "get_cast_status",
            json!({"arrival": {"outcome": "arrived"}, "charging": false, "phase": null, "plot": null}),
        );

        let hb = LeaseHeartbeat::new();
        let steps = parse_mission_str(
            r#"[{"do": "cast", "point": [1000000000.0, 0.0, 0.0], "refuel": true}]"#,
        )
        .unwrap();
        let report = run_mission(
            &mut client,
            &steps,
            &RunOptions {
                poll_interval: Duration::ZERO,
                external_lease_renewer: true,
                heartbeat: Some(Arc::clone(&hb)),
                ..RunOptions::default()
            },
        )
        .await
        .expect("cast must commit on nested plot.aligned and land cleanly");
        assert_eq!(report.steps[0].status, "ok");
        assert_eq!(
            client
                .history()
                .iter()
                .filter(|c| c.command == "cast_commit")
                .count(),
            1,
            "must commit exactly once even when commit returns pending: true"
        );
        assert!(hb.is_alive(Duration::from_secs(5)));
    }

    #[tokio::test(start_paused = true)]
    async fn a_committed_cast_that_never_charges_is_given_up_whatever_phase_is_shown() {
        let to = [500_000.0, 0.0, 5.0e10];
        for phase in ["landing", "formation"] {
            let mut game = LeapGame::new([500_000.0, 0.0, 0.0], to, 0.0);
            (game.phase, game.dud) = (Some(phase), true);
            let options = RunOptions::default();
            let cast = execute_cast(&mut game, None, Some(to), None, false, 0.0, &options);
            let err = Box::pin(cast).await.unwrap_err().to_string();
            assert!(err.contains("did not start charging within 30s"), "{phase}: {err}");
            assert!(game.time_s < 45.0 && game.aborts == 1, "{phase}: after {:.0} s", game.time_s);
        }
    }

    #[tokio::test]
    async fn a_cast_to_a_site_the_ship_has_reached_is_done() {
        let steps = parse_mission_str(r#"[{"do": "cast", "target_id": 600001, "refuel": false}]"#).unwrap();
        for (left_m, plots) in [(797.0, 0), (1_003.0, 1)] {
            let mut client = MockClient::new();
            seed_safe_space(&mut client);
            client.set_default("list_cargo", json!({"items": []}));
            let quote = json!({"castable": true, "arrival": 1.0, "distance": left_m, "external_k": 2.7});
            client.set_default("get_cast_quote", quote);
            let refusal = gmind_client::GameError::new(-32000, "refused", "no cast in this test");
            client.push_error("cast_plot", refusal);
            let ended = run_mission(&mut client, &steps, &RunOptions::default()).await;
            let plotted = client.history().iter().filter(|c| c.command == "cast_plot").count();
            assert_eq!((plotted, ended.is_ok()), (plots, plots == 0), "{left_m} m: {ended:?}");
        }
    }

    #[tokio::test]
    async fn execute_cast_aborts_and_fails_instead_of_hanging_when_unaligned_or_not_charging() {
        // Case 1: never aligns -> aborts plot and fails without calling cast_commit.
        let steps = parse_mission_str(
            r#"[{"do": "cast", "point": [1000000000.0, 0.0, 0.0], "refuel": false}]"#,
        )
        .unwrap();
        let turning = json!({"charging": false, "phase": null, "plot": {"aligned": false, "off_rad": 0.9}});
        let casting = json!({"charging": true, "phase": {"name": "formation", "left_s": 4.0}, "plot": null});
        for (status, waited_for) in [
            (turning, "waited for the ship to turn (0.900 rad off)"),
            (casting, "waited for another cast to end (formation, 4.0 s left)"),
        ] {
            let mut client = MockClient::new();
            seed_safe_space(&mut client);
            client.set_default("list_cargo", json!({"items": []}));
            client.set_default(
                "get_cast_quote",
                json!({"castable": true, "arrival": 1.0, "landing_spread": 50_000.0, "external_k": 2.7}),
            );
            client.set_default("cast_plot", json!({"aligning": true}));
            client.set_default("cast_abort", json!({"ok": true}));
            client.set_default("get_cast_status", status);
            let err = run_mission(
                &mut client,
                &steps,
                &RunOptions {
                    poll_interval: Duration::ZERO,
                    max_flight_polls: 3,
                    ..RunOptions::default()
                },
            )
            .await
            .expect_err("unaligned cast must fail instead of hanging or committing");
            assert!(err.to_string().ends_with(waited_for), "{err:#}");
            assert!(client.history().iter().any(|c| c.command == "cast_abort"));
            assert!(!client.history().iter().any(|c| c.command == "cast_commit"));
        }

        // Case 2: aligns and commits, but never enters charging/transit -> aborts and fails.
        let mut client2 = MockClient::new();
        seed_safe_space(&mut client2);
        client2.set_default("list_cargo", json!({"items": []}));
        client2.set_default(
            "get_cast_quote",
            json!({"castable": true, "arrival": 1.0, "landing_spread": 50_000.0, "external_k": 2.7}),
        );
        client2.set_default("cast_plot", json!({"aligning": true}));
        client2.set_default("cast_commit", json!({"pending": true}));
        client2.set_default("cast_abort", json!({"ok": true}));
        client2.set_default(
            "get_cast_status",
            json!({"arrival": null, "charging": false, "phase": null, "plot": {"aligned": true, "off_rad": 0.0001}}),
        );
        let err2 = run_mission(
            &mut client2,
            &steps,
            &RunOptions {
                poll_interval: Duration::ZERO,
                max_flight_polls: 3,
                ..RunOptions::default()
            },
        )
        .await
        .expect_err("cast that never enters charge phase must abort and fail");
        assert!(
            err2.to_string().contains("never entered charge/transit"),
            "{err2:#}"
        );
        assert!(client2.history().iter().any(|c| c.command == "cast_abort"));
    }

    #[tokio::test]
    async fn execute_cast_aborts_uncommitted_plot_on_daemon_swap_or_stop_control_file() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        client.set_default("list_cargo", json!({"items": []}));
        client.set_default(
            "get_cast_quote",
            json!({"castable": true, "arrival": 1.0, "landing_spread": 50_000.0, "external_k": 2.7}),
        );
        client.set_default("cast_plot", json!({"aligning": true}));
        client.set_default("cast_abort", json!({"ok": true}));
        client.set_default(
            "get_cast_status",
            json!({"arrival": null, "charging": false, "phase": null, "plot": {"aligned": false, "off_rad": 0.9}}),
        );

        let dir = std::env::temp_dir().join(format!(
            "gmind-cast-swap-ctrl-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let ctrl = dir.join("control.json");
        crate::daemon::write_swap_request(&ctrl, "upgrade binary").unwrap();

        let err = execute_cast(
            &mut client,
            None,
            Some([1_000_000_000.0, 0.0, 0.0]),
            None,
            false,
            0.0,
            &RunOptions {
                poll_interval: Duration::ZERO,
                control_file: Some(ctrl),
                ..RunOptions::default()
            },
        )
        .await
        .expect_err("swap control file must abort uncommitted cast cleanly");
        assert!(err.to_string().contains("daemon swap requested"), "{err:#}");
        assert!(client.history().iter().any(|c| c.command == "cast_plot"));
        assert!(client.history().iter().any(|c| c.command == "cast_abort"));
        assert!(!client.history().iter().any(|c| c.command == "cast_commit"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn execute_cast_waits_out_post_cast_cooldown_and_waits_for_arrival_after_charge() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        client.set_default("list_cargo", json!({"items": []}));
        // First quote reports post-cast cooldown; second quote succeeds.
        client.push_reply(
            "get_cast_quote",
            json!({"castable": false, "arrival": 1.0, "cooldown_s": 12.0, "landing_spread": 20.0, "external_k": 2.7}),
        );
        client.set_default(
            "get_cast_quote",
            json!({"castable": true, "arrival": 1.0, "cooldown_s": 0.0, "landing_spread": 20.0, "external_k": 2.7}),
        );
        client.set_default("cast_plot", json!({"aligning": true}));
        client.set_default("cast_commit", json!({"pending": false}));
        // Align -> Charge -> early plotted=false/charging=false with arrival=null -> real arrival!
        client.push_reply(
            "get_cast_status",
            json!({"arrival": null, "charging": false, "phase": null, "plot": {"aligned": true, "off_rad": 0.0001}}),
        );
        client.push_reply(
            "get_cast_status",
            json!({"arrival": null, "charging": true, "phase": {"name": "charge", "left_s": 5.0}, "plot": {"aligned": true}}),
        );
        client.push_reply(
            "get_cast_status",
            json!({"arrival": null, "charging": false, "phase": null, "plot": null}),
        );
        client.set_default(
            "get_cast_status",
            json!({"arrival": {"outcome": "arrived"}, "charging": false, "phase": null, "plot": null}),
        );

        let steps = parse_mission_str(
            r#"[{"do": "cast", "point": [1000000000.0, 0.0, 0.0], "refuel": false}]"#,
        )
        .unwrap();
        let report = run_mission(
            &mut client,
            &steps,
            &RunOptions {
                poll_interval: Duration::ZERO,
                ..RunOptions::default()
            },
        )
        .await
        .expect("cast must wait out cooldown and wait for arrival before returning");
        assert_eq!(report.steps[0].status, "ok");
        assert_eq!(
            client
                .history()
                .iter()
                .filter(|c| c.command == "get_cast_quote")
                .count(),
            2,
            "must re-quote after cooldown_s > 0"
        );
        assert_eq!(
            client
                .history()
                .iter()
                .filter(|c| c.command == "get_cast_status")
                .count(),
            4,
            "must not exit early on plotted=false/charging=false before arrival populates"
        );
    }

    /// Scripted trip home for `go_home`: two Stargate hops, then a cast to `home_point`.
    fn two_hop_trip_home() -> (MockClient, RunOptions) {
        let mut client = MockClient::new();
        client.set_default(
            "get_temperature",
            json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
        );
        client.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
        client.set_default(
            "get_vitals",
            json!({"hull_hp": 2100.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 257.0, "fuel": 650.0}),
        );
        client.set_default("list_ships", json!({"ships": []}));
        client.set_default("list_cargo", json!({"items": []}));
        client.set_default("get_flight_input", json!({"guided": {"flight": null}}));
        client.set_default("get_direction", json!({"direction": [1.0, 0.0, 0.0], "distance": 500.0, "centre_distance": 500.0}));
        client.set_default("get_cast_quote", json!({"castable": true, "arrival": 1.0, "fuel_kg": 170.0, "landing_spread": 40.0, "external_k": 2.7}));
        client.set_default("cast_plot", json!({"ok": true}));
        client.set_default("cast_commit", json!({"ok": true}));
        client.set_default("jump", json!({"ok": true}));
        client.set_default("fly_to", json!({"ok": true}));
        client.set_default("stop", json!({"ok": true}));
        client.set_default(
            "list_cast_targets",
            json!({"targets": [
                {"kind": "site", "name": "SYS-MID", "target_id": 60000010, "distance": 1.0e11},
                {"kind": "site", "name": "SYS-HOME", "target_id": 60000020, "distance": 1.0e11}
            ]}),
        );
        client.set_default(
            "list_overview",
            json!({"objects": [
                {"ball_id": "gate-mid", "type_name": "Stargate", "name": "Stargate (SYS-MID)", "distance": 500.0},
                {"ball_id": "gate-home", "type_name": "Stargate", "name": "Stargate (SYS-HOME)", "distance": 500.0}
            ]}),
        );
        client.set_default(
            "list_nearby",
            json!({"objects": [
                {"ball_id": "gate-mid", "type_name": "Stargate", "name": "Stargate (SYS-MID)", "distance": 500.0},
                {"ball_id": "gate-home", "type_name": "Stargate", "name": "Stargate (SYS-HOME)", "distance": 500.0}
            ]}),
        );
        for _ in 0..3 {
            client.push_reply(
                "get_cast_status",
                json!({"arrival": null, "charging": false, "phase": null, "plot": {"aligned": true, "off_rad": 0.0001}}),
            );
            client.push_reply(
                "get_cast_status",
                json!({"arrival": {"outcome": "arrived"}, "charging": false, "phase": null, "plot": null}),
            );
        }
        client.set_default(
            "get_cast_status",
            json!({"arrival": {"outcome": "arrived"}, "charging": false, "phase": null, "plot": null}),
        );
        client.push_reply(
            "list_known_systems",
            json!({
                "here": {"id": 30_000_003, "name": "SYS-FAR"},
                "systems": [{"id": 30_000_001, "name": "SYS-HOME", "stargate_jumps": 2, "via": ["SYS-MID"]}]
            }),
        );
        client.set_default(
            "list_known_systems",
            json!({
                "here": {"id": 30_000_002, "name": "SYS-MID"},
                "systems": [{"id": 30_000_001, "name": "SYS-HOME", "stargate_jumps": 1, "via": []}]
            }),
        );

        let sys3 = json!({"in_space": true, "ball_id": "self-3", "solar_system_id": 30_000_003, "position": [0.0, 0.0, 0.0], "speed": 0.0});
        let sys2 = json!({"in_space": true, "ball_id": "self-2", "solar_system_id": 30_000_002, "position": [0.0, 0.0, 0.0], "speed": 0.0});
        let sys1_far = json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 30_000_001, "position": [500_000.0, 0.0, 0.0], "speed": 0.0});
        let sys1_home = json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 30_000_001, "position": [10_000.0, 0.0, 0.0], "speed": 0.0});
        // Ship reads per leg: each jump moves the ship one system on, and the last cast takes it home.
        for (state, reads) in [(sys3, 5), (sys2, 6), (sys1_far, 4)] {
            for _ in 0..reads {
                client.push_reply("get_ship_state", state.clone());
            }
        }
        client.set_default("get_ship_state", sys1_home);

        let mut opts = RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        };
        opts.fuel_policy.home_system_id = Some(30_000_001);
        opts.fuel_policy.home_system_name = Some("SYS-HOME".into());
        opts.fuel_policy.home_point = Some([10_000.0, 0.0, 0.0]);
        opts.fuel_policy.bingo_enforce = Some(true);
        (client, opts)
    }

    #[tokio::test]
    async fn go_home_routes_two_gate_hops_via_list_known_systems_and_casts_to_home_point() {
        let (mut client, opts) = two_hop_trip_home();

        let out = execute_go_home(&mut client, None, None, None, false, true, 0.0, &opts)
            .await
            .expect("go_home must plan 2 gate hops and cast to home_point without self-blocking on bingo");
        assert_eq!(out["hops_jumped"], json!(2));
        assert_eq!(out["route_taken"], json!(["SYS-MID", "SYS-HOME"]));
        assert_eq!(out["final_system_id"], json!(30_000_001));
        assert_eq!(out["shaded"], json!(true));
        let jumps: Vec<_> = client
            .history()
            .iter()
            .filter(|c| c.command == "jump")
            .map(|c| c.arguments["ball_id"].as_str().unwrap_or(""))
            .collect();
        assert_eq!(jumps, vec!["gate-mid", "gate-home"]);
        let last_plot = client.history().iter().rfind(|c| c.command == "cast_plot").unwrap();
        assert_eq!(last_plot.arguments["x"], json!(10_000.0), "the last cast must aim at home_point");
    }

    #[tokio::test]
    async fn go_home_in_a_stack_mission_casts_home_while_listed_and_stops_once_removed() {
        let dir = tempfile::tempdir().unwrap();
        let stack_path = dir.path().join("stack.toml");
        let list_only = |id: &str| {
            crate::stack::save_stack_file(
                &stack_path,
                &crate::stack::StackFile {
                    format: 1,
                    missions: vec![crate::stack::StackFileEntry {
                        id: id.into(),
                        priority: 1,
                        path: "trip.json".into(),
                        params: std::collections::BTreeMap::new(),
                    }],
                },
            )
            .unwrap();
        };
        let calls = |client: &MockClient, command: &str| {
            client.history().iter().filter(|c| c.command == command).count()
        };

        // The manifest lists the mission that is running go_home: every cast must go through.
        list_only("home-run");
        let (mut client, mut opts) = two_hop_trip_home();
        opts.stack_file = Some(stack_path.clone());
        opts.active_goal_id = Some("home-run".into());
        let out = execute_go_home(&mut client, None, None, None, false, true, 0.0, &opts)
            .await
            .expect("go_home must finish while its mission is in the manifest");
        assert_eq!(out["final_system_id"], json!(30_000_001));
        assert_eq!(calls(&client, "cast_commit"), 3, "two gate casts and one to home_point");
        assert_eq!(calls(&client, "cast_abort"), 0);

        // Once that mission leaves the manifest, the first cast is dropped before it commits.
        list_only("another-mission");
        let (mut client, mut opts) = two_hop_trip_home();
        opts.stack_file = Some(stack_path.clone());
        opts.active_goal_id = Some("home-run".into());
        let err = execute_go_home(&mut client, None, None, None, false, true, 0.0, &opts)
            .await
            .expect_err("removing the running mission must interrupt go_home");
        assert!(
            format!("{err:#}").contains("mission \"home-run\" removed from stack manifest"),
            "{err:#}"
        );
        assert_eq!(calls(&client, "cast_commit"), 0);
        assert_eq!(calls(&client, "cast_abort"), 1);
        assert_eq!(calls(&client, "stop"), 1);
    }

    #[tokio::test]
    async fn plan_home_route_hops_falls_back_to_waypoint_route_and_atlas_bfs() {
        // Tier 2: list_known_systems omits home, add_waypoint + get_route resolves it and clears route.
        let mut client = MockClient::new();
        client.set_default("list_known_systems", json!({"here": {"id": 30_000_003}, "systems": []}));
        client.set_default("clear_route", json!({"ok": true}));
        client.set_default("add_waypoint", json!({"pending": true}));
        client.push_reply("get_route", json!({"jumps": []}));
        client.push_reply(
            "get_route",
            json!({"jumps": [
                {"id": 30_000_002, "name": "SYS-MID"},
                {"id": 30_000_001, "name": "SYS-HOME"}
            ]}),
        );
        let hops = plan_home_route_hops(
            &mut client,
            30_000_003,
            Some(30_000_001),
            None,
            None,
            Duration::ZERO,
        )
        .await
        .expect("tier 2 waypoint route must resolve home_system_id");
        assert_eq!(hops, vec!["SYS-MID", "SYS-HOME"]);
        assert_eq!(
            client
                .history()
                .iter()
                .filter(|c| c.command == "clear_route")
                .count(),
            2
        );

        // Tier 3: both star-map queries fail/empty -> local Atlas BFS provides the route.
        let mut offline_client = MockClient::new();
        offline_client.set_default("list_known_systems", json!({"systems": []}));
        offline_client.set_default("clear_route", json!({"ok": true}));
        offline_client.set_default("add_waypoint", json!({"pending": false}));
        offline_client.set_default("get_route", json!({"jumps": []}));
        let mut atlas = ghost_world::Atlas::default();
        atlas.record_gate_link(30_000_003, Some("SYS-FAR"), 30_000_002, Some("SYS-MID"), 1000);
        atlas.record_gate_link(30_000_002, Some("SYS-MID"), 30_000_001, Some("SYS-HOME"), 2000);
        let hops = plan_home_route_hops(
            &mut offline_client,
            30_000_003,
            Some(30_000_001),
            None,
            Some(&atlas),
            Duration::ZERO,
        )
        .await
        .expect("tier 3 atlas BFS must resolve multi-hop route");
        assert_eq!(hops, vec!["SYS-MID", "SYS-HOME"]);
    }

    #[tokio::test]
    async fn execute_jump_keeps_approaching_across_early_fly_to_ends_until_within_2500m() {
        let mut client = MockClient::new();
        client.set_default(
            "get_temperature",
            json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
        );
        client.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
        client.set_default(
            "get_vitals",
            json!({"hull_hp": 2100.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 257.0, "fuel": 650.0}),
        );
        client.set_default("list_ships", json!({"ships": []}));
        client.set_default("list_cargo", json!({"items": []}));
        client.set_default("list_nearby", json!({"objects": []}));
        client.set_default(
            "list_overview",
            json!({"objects": [{
                "ball_id": "gate-1",
                "type_name": "Stargate",
                "name": "Stargate (SYS-HOME)",
                "distance": 5409.5
            }]}),
        );
        client.set_default(
            "get_flight_input",
            json!({"suppressed": false, "guided": {"flight": null, "last_end": "pilot took control"}}),
        );
        client.set_default("fly_to", json!({"issued": true}));
        client.set_default("jump", json!({"issued": true, "gate": "npc"}));
        // Simulate 3 partial fly_to closes before entering 2,300 m range. The distance is read before and
        // after each flight.
        for distance in [5409.5, 5409.5, 4877.5, 4877.5, 3400.0, 3400.0] {
            client.push_reply("get_direction", json!({"direction": [1.0, 0.0, 0.0], "distance": distance}));
        }
        client.set_default("get_direction", json!({"direction": [1.0, 0.0, 0.0], "distance": 1950.0}));

        let sys_origin = json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 30_000_002, "position": [0.0, 0.0, 0.0], "speed": 77.7});
        let sys_dest = json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 30_000_001, "position": [0.0, 0.0, 0.0], "speed": 0.0});
        for _ in 0..5 {
            client.push_reply("get_ship_state", sys_origin.clone());
        }
        client.set_default("get_ship_state", sys_dest);

        let opts = RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        };
        let out = execute_jump(&mut client, Some("SYS-HOME"), None, 0.0, &opts)
            .await
            .expect("execute_jump must keep approaching until within 2,500 m");
        assert_eq!(out["to_system"], json!(30_000_001));
        assert_eq!(
            client.history().iter().filter(|c| c.command == "fly_to").count(),
            3
        );
        assert_eq!(
            client.history().iter().filter(|c| c.command == "jump").count(),
            1
        );
    }

    #[tokio::test]
    async fn execute_jump_recovers_from_within_2500m_error_by_closing_and_retrying_jump() {
        let mut client = MockClient::new();
        client.set_default(
            "get_temperature",
            json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
        );
        client.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
        client.set_default(
            "get_vitals",
            json!({"hull_hp": 2100.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 257.0, "fuel": 650.0}),
        );
        client.set_default("list_ships", json!({"ships": []}));
        client.set_default("list_cargo", json!({"items": []}));
        client.set_default("list_nearby", json!({"objects": []}));
        client.set_default(
            "list_overview",
            json!({"objects": [{
                "ball_id": "gate-1",
                "type_name": "Stargate",
                "name": "Stargate (SYS-HOME)",
                "distance": 2250.0
            }]}),
        );
        client.set_default(
            "get_direction",
            json!({"direction": [1.0, 0.0, 0.0], "distance": 2250.0}),
        );
        client.set_default(
            "get_flight_input",
            json!({"suppressed": false, "guided": {"flight": null, "last_end": "arrived"}}),
        );
        client.set_default("fly_to", json!({"issued": true}));
        client.push_error(
            "jump",
            gmind_client::GameError::new(
                -32000,
                "TooFar",
                "Get within 2500 m of the gate first (cast_plot to a site near it, then fly_to)",
            ),
        );
        client.set_default("jump", json!({"issued": true, "gate": "npc"}));

        let sys_origin = json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 30_000_002, "position": [0.0, 0.0, 0.0], "speed": 5.0});
        let sys_dest = json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 30_000_001, "position": [0.0, 0.0, 0.0], "speed": 0.0});
        for _ in 0..4 {
            client.push_reply("get_ship_state", sys_origin.clone());
        }
        client.set_default("get_ship_state", sys_dest);

        let opts = RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        };
        let out = execute_jump(&mut client, Some("SYS-HOME"), None, 0.0, &opts)
            .await
            .expect("execute_jump must recover from out-of-range jump error by flying closer");
        assert_eq!(out["to_system"], json!(30_000_001));
        let fly_calls: Vec<_> = client
            .history()
            .iter()
            .filter(|c| c.command == "fly_to")
            .collect();
        assert_eq!(fly_calls.len(), 1);
        assert_eq!(fly_calls[0].arguments["distance"], json!(1000.0));
        assert_eq!(
            client.history().iter().filter(|c| c.command == "jump").count(),
            2
        );
    }
}
