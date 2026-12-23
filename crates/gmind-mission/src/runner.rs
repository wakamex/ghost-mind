//! Runs a mission step by step, and has the options that all steps are run with. What a step does is in `exec`.

use crate::daemon::{EventSignals, LeaseHeartbeat};
use crate::dry_run::plan_step_dry_run;
use crate::duel::DuelPolicy;
use crate::exec::beam::Faces;
use crate::exec::cast::execute_cast;
use crate::exec::combat::FightTrack;
use crate::exec::craft::{execute_craft, is_no_active_job_error};
use crate::exec::dock::{docked, is_full_hold_error, undock};
use crate::exec::escape::{check_stop_or_combat_signal, execute_step_with_guard_resume, handle_inflight_abort};
use crate::exec::fit::{execute_install, execute_install_exterior, execute_set_module_online};
use crate::exec::flight::{fly_object_guarded, fly_point_guarded};
use crate::exec::harvest::RocksSeen;
use crate::exec::home::execute_go_home;
use crate::exec::jump::execute_jump;
use crate::exec::laid_cast::execute_laid_cast;
use crate::exec::nav::{WaypointDetourHook, ensure_arrived, fly_into_shade, fly_point};
use crate::exec::pace::{Patience, Trend, wait_for};
use crate::exec::pickup::{come_into_reach, lootable_within, matching_loot_targets, reel_in};
use crate::exec::route::{fly_route, place_of};
use crate::exec::{ExecContext, Progress};
use crate::fuel::FuelPolicy;
use crate::guard::NoShade;
use crate::overlay::{AvoidZone, CrechePlan, avoided};
use crate::resolve::{
    DEFAULT_SHADE_CLEARANCE_M, compute_anti_sun_shade_point, count_cargo_qty, find_cargo_item, find_nearest_occluder,
    resolve_module, resolve_target,
};
use crate::safety::{
    SafetyLimits, SafetySnapshot, SafetyVerdict, evaluate_inflight, evaluate_preflight, read_safety_snapshot,
};
use crate::step::{MissionStep, Step, refuse_repeating};
use crate::telemetry::LogSink;
use anyhow::{Context, Result, bail};
use ghost_world::safety_filter::{WorldState, is_weak_raider};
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
pub(crate) const OBJECT_GAP_M: f64 = 200.0;
/// Default search radius (m) for the `shade` step.
pub(crate) const DEFAULT_SHADE_SEARCH_M: f64 = 30_000.0;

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
    /// How far the step under way has come, shared by its tries.
    pub progress: Arc<Progress>,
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
            progress: Arc::default(),
            fight_track: Arc::default(),
        }
    }
}

impl RunOptions {
    /// Writes a decision into the log, if there is one.
    pub(crate) fn log_decision(&self, what: &str, payload: Value) {
        if let Some(sink) = &self.log {
            sink.write("decision", what, payload);
        }
    }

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

/// Makes the future of a step on the heap. Made in `execute_step` itself, those of all kinds of steps would take their
/// room on the stack while any step runs.
pub(crate) fn on_heap<F: Future>(step: impl FnOnce() -> F) -> std::pin::Pin<Box<F>> {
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
            let mut ctx = ExecContext::new(baseline_hull_damage, options);
            let mut left = None;
            let mut ahead = targets.iter();
            let (mut taken, mut units, mut aboard): (usize, f64, Option<f64>) = options.progress.get();
            loop {
                // A piece that was on its way at an interruption can come aboard all the same.
                let now = count_cargo_qty(client, object_type).await?;
                let came = now - aboard.replace(now).unwrap_or(now);
                if came > 0.0 {
                    (taken, units) = (taken + 1, units + came);
                }
                options.progress.set(&(taken, units, aboard));
                if taken >= limit || left.as_deref().is_some_and(is_full_hold_error) {
                    break;
                }
                let Some(ball_id) = ahead.next() else { break };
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
                left = on_heap(|| reel_in(client, ball_id, object_type, &mut ctx)).await?.left;
            }
            if targets.is_empty() && taken == 0 {
                bail!("no \"{object_type}\" found within {:.0} km", r / 1000.0);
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
            let min_room_m3 = room.unwrap_or(0.0);
            let lootable = lootable_within(client, radius.unwrap_or(30_000.0)).await?;
            let targets = matching_loot_targets(&lootable, object_type.as_deref());
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            let (mut looted, mut left) = (0usize, None);
            for (ball_id, object) in targets {
                let dist = client
                    .call("get_direction", json!({"ball_id": ball_id}))
                    .await
                    .ok()
                    .and_then(|d| d["distance"].as_f64())
                    .unwrap_or(0.0);
                if let Some(why) = on_heap(|| come_into_reach(client, &ball_id, dist, &mut ctx)).await? {
                    left = Some(why);
                    continue;
                }
                if on_heap(|| crate::exec::dock::loot_with_room(client, &ball_id, min_room_m3, &mut ctx)).await? {
                    looted += 1;
                    // Where it lay tells what left it, such as a raider that a drill destroyed there.
                    let at = place_of(client, &ball_id).await.ok().flatten();
                    let (kind, group) = (&object["type_name"], &object["group_name"]);
                    options.log_decision("looted", json!({"ball_id": ball_id, "type": kind, "group": group, "at": at}));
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
            let mut waited = Duration::from_secs_f64(options.progress.get());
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
                options.progress.set(&waited.as_secs_f64());
            }
            json!({"waited_s": seconds})
        }
        Step::Use { item_type } => {
            let item_id = find_cargo_item(client, item_type)
                .await?
                .with_context(|| format!("no \"{item_type}\" found in cargo"))?;
            let result = client.call("use_item", json!({"item_id": item_id})).await?;
            if item_type.eq_ignore_ascii_case("Thermal Salve") {
                options.log_decision("salve", json!({"goal_id": options.active_goal_id, "type": item_type}));
            }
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
        Step::Undock {} if !docked(client).await => json!({"docked": false}),
        Step::Undock {} => json!({"result": undock(client, options).await?}),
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

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::exec::leap_game::{LeapGame, THEIRS};
    use crate::resolve::{add, norm, sub};
    use crate::step::parse_mission_str;
    use gmind_client::MockClient;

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

    pub(crate) fn seed_safe_space(client: &mut MockClient) {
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
        for _ in 0..2 {
            client.push_reply("list_cargo", json!({"items": []}));
        }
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

}
