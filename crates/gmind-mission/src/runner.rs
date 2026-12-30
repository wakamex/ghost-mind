//! Flies missions, and has the options that all steps are run with. The loop they fly in is in `session`, and what a step
//! does is in `exec`.

use crate::arbiter::{ActiveGoal, Outcome, StackWatch, mission_to_active_goal};
use crate::daemon::{EventSignals, LeaseHeartbeat};
use crate::dry_run::preview;
use crate::exec::beam::Faces;
use crate::exec::can::{execute_can_put, execute_can_take};
use crate::exec::cast::execute_cast;
use crate::exec::combat::FightTrack;
use crate::exec::craft::is_no_active_job_error;
use crate::exec::dock::{FuelWanted, docked, execute_refuel, is_full_hold_error, see_emptied, undock};
use crate::exec::fit::{
    execute_deliver_section, execute_detach_section, execute_install, execute_install_exterior,
    execute_link_modules, execute_merge_section, execute_move_cargo, execute_move_module,
    execute_rename_ship, execute_set_module_online, execute_uninstall, execute_unlink_modules,
};
use crate::exec::flight::{Destination, fly_into_drill_reach, fly_object_guarded_checked};
use crate::exec::gun_power::GunPower;
use crate::exec::harvest::RocksSeen;
use crate::exec::home::execute_go_home;
use crate::exec::jump::execute_jump;
use crate::exec::laid_cast::execute_laid_cast;
use crate::exec::nav::{WaypointDetourHook, check_place, fly_into_shade};
use crate::exec::pickup::{come_into_reach, lootable_within, matching_loot_targets, reel_in, wants_cargo_container};
use crate::exec::route::{fly_route, place_of};
use crate::exec::shade::seek_shade;
use crate::exec::shell::{execute_create_crown, execute_crown_shell, use_item};
use crate::exec::shield::execute_shield;
use crate::exec::wreck_clock::WreckClock;
use crate::exec::gate::StackManifestCache;
use crate::exec::{ExecContext, Progress};
use crate::guard::{EscapeMemory, NoShade};
use crate::lint::is_forbidden_raw_command;
#[cfg(test)]
use crate::mission::Mission;
#[cfg(test)]
use crate::overlay::AvoidZone;
use crate::overlay::{LocalOverlay, avoided};
use crate::plan::check_all_requirements;
use crate::resolve::{
    DEFAULT_SHADE_CLEARANCE_M, compute_anti_sun_shade_point, count_cargo_qty,
    resolve_target_settling,
};
use crate::safety::{
    SafetyLimits, SafetySnapshot, SafetyVerdict, evaluate_preflight, read_safety_snapshot,
};
use crate::session::fly;
use crate::stack::{HotReloadEvent, MergedStep, StackedMission, StackedMissionSummary, merge_mission_stack, vet};
use crate::step::{MissionStep, ModuleTarget, Step, refuse_repeating};
use crate::telemetry::LogSink;
use anyhow::{Result, bail};
use ghost_world::safety_filter::{WorldState, is_weak_raider};
use gmind_client::GhostClient;
use serde::Serialize;
use serde_json::{Value, json};
use std::fmt;
use std::path::{Path, PathBuf};
use std::slice;
use std::sync::Arc;
use std::time::Duration;

/// Default gap (m) when flying to a coordinate or shade point.
pub(crate) const POINT_GAP_M: f64 = 50.0;
/// Default gap (m) when flying to a target object.
pub(crate) const OBJECT_GAP_M: f64 = 200.0;

/// Options controlling mission execution.
#[derive(Debug, Clone)]
pub struct RunOptions {
    /// When true, resolves targets and runs preflight checks without claiming a lease or moving.
    pub dry_run: bool,
    /// When true, allows `{"do": "call", ...}` steps to run.
    pub allow_raw_call: bool,
    /// When true (default), the loop gets the ship away from whoever attacks it and from the heat, by the best plan of
    /// `ghost_world::safety_filter`. When false, it only stops the ship, and the mission is over.
    pub auto_escape: bool,
    /// When true (default), a mission goes on after an escape from heat, Strain or players who did nothing. After an
    /// attack one that flies is over in any case.
    pub auto_resume: bool,
    /// The pilot's own settings: places to keep away from, the fuel policy, the ways through the creches, and what is
    /// known of other pilots.
    pub overlay: Arc<LocalOverlay>,
    /// Safety thresholds checked before and during execution, as `overlay` has [tightened](LocalOverlay::tighten_limits)
    /// them.
    pub limits: SafetyLimits,
    /// Connected game client process ID (from registry), used in `client_stuck` alerts so external
    /// recovery targets only this profile's client when multiple accounts run.
    pub client_pid: Option<u64>,
    /// Connected character name (from registry), persisted in `daemon.status.json` so auto-update
    /// swaps and restarts bind back to the same client when multiple game instances run.
    pub character_name: Option<String>,
    /// Last jettison can `ball_id` put out by `Step::CanPut` in this mission, used by `Step::CanTake`
    /// when `ball_id` is omitted.
    pub last_can_ball_id: Arc<std::sync::Mutex<Option<String>>>,
    /// Recent jettison timestamps shared across steps and missions in this session to pace `can_put`
    /// and jettison helpers under the game's 5-in-5-minutes rate limit.
    pub jettison_times: Arc<std::sync::Mutex<std::collections::VecDeque<tokio::time::Instant>>>,
    /// Latest observed sunlit `(solar_system_id, position, external_k)` in this session so shaded
    /// pre-departure thermal checks know the local sunlight temperature even before atlas frostline
    /// calibration (scoped within 1,000 km of the observed position).
    pub last_sunlit_k: Arc<std::sync::Mutex<Option<(u64, ghost_world::shapes::Vec3, f64)>>>,
    /// Poll interval while waiting for guided flight or wait steps.
    pub poll_interval: Duration,
    /// Maximum poll iterations for one guided flight leg before timing out.
    pub max_flight_polls: usize,
    /// Optional `watch.ndjson` telemetry sink for recording `psf_snapshot` certifier decisions.
    pub log: Option<LogSink>,
    /// Takes a line for a person who watches, about what happens now.
    pub tell: Option<fn(&str)>,
    /// Optional local persistent spatial atlas (remembered verified shades, stars, kill/hazard zones).
    pub atlas: Option<ghost_world::Atlas>,
    /// Where to look for a file with the wreck fields that [others know
    /// of](crate::exec::wreck_fields::wreck_table_beside).
    pub wreck_table: Option<PathBuf>,
    /// When the wrecks of the system are exchanged, as far as the daemon has seen it.
    pub wreck_clock: Option<WreckClock>,
    /// Optional daemon control file checked between steps and inside poll loops so `--stop` halts
    /// active missions and crafts immediately.
    pub control_file: Option<PathBuf>,
    /// Optional Pipe 1 `EventSignals` feed for immediate combat-event preemption and wakeup.
    pub signals: Option<Arc<EventSignals>>,
    /// Messages with the peers on the roster of gmind comms, for a step that agrees on something with another ship.
    pub messenger: Option<Arc<dyn crate::spar::Messenger>>,
    /// What the task that keeps the writer lease tells of it: that it was claimed anew, or is lost.
    pub heartbeat: Arc<LeaseHeartbeat>,
    /// Optional external timed collision/octree detour hook (`--detour-hook CMD`).
    pub detour_hook: Option<WaypointDetourHook>,
    /// Optional `stack.toml` manifest path monitored while a mission step is running so removing
    /// `active_goal_id` from the manifest interrupts the running step immediately.
    pub stack_file: Option<PathBuf>,
    /// Mtime-cached view of `stack_file` active mission IDs to avoid per-poll TOML parsing.
    pub stack_cache: Arc<StackManifestCache>,
    /// Mission ID in `stack_file` currently executing this delegated step. Leave unset for goals
    /// that are never listed there, such as the daemon's own `bingo-home` return.
    pub active_goal_id: Option<String>,
    /// True when `active_goal_id` is an `order_id`-backed script order (not listed in `stack.toml`,
    /// so `stop_asked` skips the `stack.toml` removal check while `MachineWork::beside` still runs).
    pub is_script_order: bool,
    /// True when the active mission/order explicitly carries `override_escape: true` (rescue order
    /// taking over from `EscapeMode`, bypassing 450 K pre-flight refusals while keeping anti-star
    /// hard stops and Thermal Salve protection active).
    pub override_escape: bool,
    /// Shared `loss_forecast` tracker between the daemon loop (`Session::watch_loss_forecast`) and
    /// blocking step executors (`ExecContext::read`) so step-level alerts and clearing records stay
    /// in sync without duplicates or orphaned active records.
    pub loss_forecast: Arc<std::sync::Mutex<crate::session::LossForecastTracker>>,
    /// Runtime least-privilege scope ceiling from the active mission's `allow.scopes` block.
    /// Empty for internal daemon duties or unrestricted CLI `--step` commands.
    pub allowed_scopes: Vec<String>,
    /// Optional fight-back policy override scoped to the currently active mission (`None` = use
    /// `overlay.when_attacked`). Never persisted; reverts automatically when the mission ends.
    pub when_attacked_override: Option<crate::duel::WhenAttacked>,
    /// Lets casts commit below the bingo-fuel floor because they are part of the trip home.
    pub exempt_from_bingo: bool,
    /// Lets casts go although they take somebody along, because the ship is in danger where it is.
    pub is_fleeing: bool,
    /// Keeps the ship from breaking its cast off for a Leap, because it casts for want of the charge for one.
    pub casts_anyway: bool,
    /// Lets a cast home go straight there although a stranger could follow it, because the ship cannot go by an [empty
    /// place](crate::exec::unseen) first.
    pub goes_straight: bool,
    /// The ships that the cast of this step has to take along, by their names or those of their pilots.
    pub along: Vec<String>,
    /// Where the beam last hit each rock. Runs with clones of the same options share it.
    pub faces: Arc<Faces>,
    /// Where the ship last saw each rock from, shared in the same way.
    pub rocks_seen: Arc<RocksSeen>,
    /// Where the ship was to find shade and stood in the sun, shared in the same way.
    pub no_shade: Arc<NoShade>,
    /// Per-session escape anti-repeat ring buffer and entropy counter.
    pub escape_memory: Arc<EscapeMemory>,
    /// The wrecks that a round leaves out, because one before it has been to them.
    pub known_wrecks: Vec<String>,
    /// How far the targets of the `kite_drill` that comes after the step under way may be. A travel to a ship that the
    /// game lists is over once that ship is within this reach and no Leap drives ours.
    pub drill_reach_m: Option<f64>,
    /// Preferred standoff distance (m) of the `kite_drill` that comes after the step under way.
    pub drill_standoff_m: Option<f64>,
    /// Whether an armed `kite_drill` follows later in the same mission (attack transit mode).
    pub has_following_drill: bool,
    /// Explicit player `pilot_id` targeted by a later `kite_drill` in the same mission.
    pub next_drill_pilot: Option<u64>,
    /// How far the step under way has come, shared by its tries.
    pub progress: Arc<Progress>,
    /// Where fight-back has seen the ship it shoots at, shared in the same way.
    pub fight_track: Arc<FightTrack>,
    /// When the ship switched its gun on for a fight that may come, shared in the same way.
    pub gun_power: Arc<GunPower>,
    /// Cargo fuel mass (kg) reserved for upcoming `can_put` delivery steps in the active mission.
    /// When positive, casts skip opportunistic post-landing tank top-ups and cap pre-cast safety
    /// refuels at the cast floor so delivery fuel is not drained into already-adequate fuel bays.
    pub reserved_cargo_fuel_kg: f64,
    /// Which running game client this is, by the id in its registry entry. One that starts again gets another.
    pub instance_id: Option<String>,
}

impl Default for RunOptions {
    fn default() -> Self {
        Self {
            dry_run: false,
            allow_raw_call: false,
            auto_escape: true,
            auto_resume: true,
            overlay: Arc::default(),
            limits: SafetyLimits::default(),
            client_pid: None,
            character_name: None,
            last_can_ball_id: Arc::new(std::sync::Mutex::new(None)),
            jettison_times: Arc::new(std::sync::Mutex::new(std::collections::VecDeque::new())),
            last_sunlit_k: Arc::new(std::sync::Mutex::new(None)),
            poll_interval: Duration::from_secs(2),
            max_flight_polls: 180,
            log: None,
            tell: None,
            atlas: None,
            wreck_table: None,
            wreck_clock: None,
            control_file: None,
            signals: None,
            messenger: None,
            heartbeat: Arc::default(),
            detour_hook: None,
            stack_file: None,
            stack_cache: Arc::default(),
            active_goal_id: None,
            is_script_order: false,
            override_escape: false,
            loss_forecast: Arc::default(),
            allowed_scopes: Vec::new(),
            when_attacked_override: None,
            exempt_from_bingo: false,
            is_fleeing: false,
            casts_anyway: false,
            goes_straight: false,
            along: Vec::new(),
            faces: Arc::default(),
            rocks_seen: Arc::default(),
            no_shade: Arc::default(),
            escape_memory: Arc::default(),
            known_wrecks: Vec::new(),
            drill_reach_m: None,
            drill_standoff_m: None,
            has_following_drill: false,
            next_drill_pilot: None,
            progress: Arc::default(),
            fight_track: Arc::default(),
            gun_power: Arc::default(),
            reserved_cargo_fuel_kg: 0.0,
            instance_id: None,
        }
    }
}

impl RunOptions {
    /// The options of a run that goes by the pilot's settings.
    pub fn by(overlay: LocalOverlay) -> Self {
        let limits = overlay.tighten_limits(SafetyLimits::default());
        Self { limits, overlay: Arc::new(overlay), ..Self::default() }
    }

    #[cfg(test)]
    pub(crate) fn out_of(avoid_zones: Vec<AvoidZone>) -> Self {
        Self::by(LocalOverlay { avoid_zones, ..LocalOverlay::default() })
    }

    /// Effective `when_attacked` rule: active mission override when present, else `overlay.when_attacked`.
    pub fn when_attacked(&self) -> crate::duel::WhenAttacked {
        self.when_attacked_override.unwrap_or(self.overlay.when_attacked)
    }

    /// Records the latest observed sunlit external temperature at `position` in `solar_system_id`.
    pub fn note_sunlit_temp(
        &self,
        solar_system_id: u64,
        position: Option<ghost_world::shapes::Vec3>,
        external_k: f64,
    ) {
        let Some(pos) = position else {
            return;
        };
        if solar_system_id == 0 || !external_k.is_finite() || external_k <= 0.0 {
            return;
        }
        if let Ok(mut guard) = self.last_sunlit_k.lock() {
            *guard = Some((solar_system_id, pos, external_k));
        }
    }

    /// Returns the latest observed sunlit external temperature for `solar_system_id` when `here` is
    /// within local range (`<= 1,000 km`) of where it was measured so a stale inner-system reading
    /// never overrides a distant outer-belt location in the same solar system.
    pub fn known_sunlit_k(
        &self,
        solar_system_id: u64,
        here: ghost_world::shapes::Vec3,
    ) -> Option<f64> {
        const LOCAL_SUNLIT_RANGE_M: f64 = 1_000_000.0;
        self.last_sunlit_k.lock().ok().and_then(|g| {
            (*g).filter(|(sys, pos, _)| {
                *sys == solar_system_id
                    && ghost_world::shapes::norm(ghost_world::shapes::sub(here, *pos))
                        <= LOCAL_SUNLIT_RANGE_M
            })
            .map(|(_, _, k)| k)
        })
    }

    /// Writes a decision into the log, if there is one.
    pub(crate) fn log_decision(&self, what: &str, payload: Value) {
        if let Some(sink) = &self.log {
            sink.write("decision", what, payload);
        }
    }

    /// Says to a person who watches what happens now.
    pub(crate) fn say(&self, line: &str) {
        if let Some(tell) = self.tell {
            tell(line);
        }
    }

    /// Adds the shade that the atlas knows of in this system, and leaves out where the ship found none.
    pub(crate) fn add_known_shade(&self, solar_system_id: u64, ws: &mut WorldState) {
        if let Some(ref atlas) = self.atlas {
            atlas.populate_world_state(solar_system_id, ws);
        }
        self.no_shade.leave_out(solar_system_id, ws);
    }

    /// Refuses a destination inside one of the overlay's avoid zones. The way home stays open, and escapes do not ask.
    pub(crate) fn check_destination(&self, solar_system_id: u64, point: [f64; 3]) -> Result<()> {
        match avoided(&self.overlay.avoid_zones, solar_system_id, point) {
            Some(why) if !self.exempt_from_bingo => bail!(why),
            _ => Ok(()),
        }
    }
}

/// What a step of a flight has come to, or would do in a dry run.
#[derive(Debug, Clone, Serialize)]
pub struct StepOutcome {
    /// The mission that the step belongs to.
    pub mission: String,
    pub index: usize,
    pub step: String,
    pub status: String,
    pub detail: Value,
}

/// A mission that was given up, at which step and why.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FailedMission {
    pub mission: String,
    pub error: String,
}

impl fmt::Display for FailedMission {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}: {}", self.mission, self.error)
    }
}

/// What has come of a flight.
#[derive(Debug, Clone, Serialize)]
pub struct RunReport {
    /// Whether nothing was flown, and the steps only say what they would do.
    pub dry_run: bool,
    pub preflight: SafetySnapshot,
    pub missions: Vec<StackedMissionSummary>,
    /// The steps that are done, in the order in which they ended.
    pub steps: Vec<StepOutcome>,
    pub failed: Vec<FailedMission>,
    /// How often the ship had to get away from a danger.
    pub escapes: u64,
    /// How the stack file has changed the missions meanwhile.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub hot_reloads: Vec<HotReloadEvent>,
}

/// Flies missions in the loop that the daemon runs too, until none is left. A `stack_file` changes them when it changes.
/// With `dry_run` in the options it only tells what their steps would do.
///
/// For a flight the caller claims the writer lease, and keeps it until the last mission is over.
pub async fn run_missions(
    client: &mut impl GhostClient,
    missions: &[StackedMission],
    stack_file: Option<&Path>,
    options: &RunOptions,
) -> Result<RunReport> {
    vet(missions, false, options)?;
    let (missions, steps, _) = merge_mission_stack(missions)?;
    let preflight = look_before(client, &missions, &steps, options).await?;
    let mut stack = stack_file.map_or_else(StackWatch::default, |path| StackWatch::new(path.to_owned()));
    stack.vet = Some(|joins, options| vet(slice::from_ref(joins), false, options));
    fly_or_preview(client, preflight, missions, &steps, stack, options).await
}

/// Flies the steps of one mission as [`run_missions`] does, and fails when it is given up.
#[cfg(test)]
pub(crate) async fn run_mission(
    client: &mut impl GhostClient,
    steps: &[MissionStep],
    options: &RunOptions,
) -> Result<RunReport> {
    let mission = Mission::declaring(steps.to_vec());
    let mission = StackedMission { assignment_id: None, id: "run".into(), priority: 1, source: None, mission };
    let report = run_missions(client, &[mission], None, options).await?;
    match report.failed.first() {
        Some(failed) => bail!("{}", failed.error),
        None => Ok(report),
    }
}

/// Refuses steps that would loosen the safety limits, raw calls that the options do not allow, and rounds that nothing but
/// the daemon ends.
pub(crate) fn check_steps(steps: &[MissionStep], options: &RunOptions) -> Result<()> {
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
            if is_forbidden_raw_command(command) {
                bail!("step {idx} uses forbidden command `{command}`; unconditionally refused");
            }
            if !options.allow_raw_call {
                bail!("step {idx} uses raw `call`; pass --allow-raw-call to run untyped catalog calls");
            }
        }
    }
    Ok(())
}

/// Looks at the ship before it flies these `steps`, and refuses a flight that would begin in danger.
pub(crate) async fn look_before(
    client: &mut impl GhostClient,
    missions: &[StackedMissionSummary],
    steps: &[MergedStep],
    options: &RunOptions,
) -> Result<SafetySnapshot> {
    let first_merged = steps.first();
    let first = first_merged.map(|first| &first.step);
    let first_mission = first_merged.and_then(|m| missions.iter().find(|s| s.id == m.mission_id));
    let indoors = first.is_some_and(Step::is_indoors);
    let pilot_target = first.and_then(|step| crate::arbiter::pilot_target_for(step, options));
    let max_death_chance = first
        .and_then(Step::max_death_chance)
        .or_else(|| first_mission.and_then(|m| m.max_death_chance))
        .unwrap_or(options.limits.max_death_chance);
    let limits = SafetyLimits { indoors, pilot_target, max_death_chance, ..options.limits.clone() };
    let preflight = read_safety_snapshot(client, &limits).await?;
    match evaluate_preflight(&preflight, &limits) {
        SafetyVerdict::Safe => {
            preflight.warnings().iter().for_each(|line| options.say(&format!("Warning: {line}.")));
            Ok(preflight)
        }
        SafetyVerdict::Refuse(reasons) => bail!("flight refused by safety preflight: {}", reasons.join("; ")),
    }
}

/// Flies the `steps` of `missions`, or tells in a dry run what they would do.
pub(crate) async fn fly_or_preview(
    client: &mut impl GhostClient,
    preflight: SafetySnapshot,
    missions: Vec<StackedMissionSummary>,
    steps: &[MergedStep],
    stack: StackWatch,
    options: &RunOptions,
) -> Result<RunReport> {
    let mut flown = Outcome::default();
    if options.dry_run {
        check_all_requirements(client, &missions).await?;
        flown.steps = preview(client, steps, options).await?;
    } else {
        let goals = missions.iter().filter_map(|mission| goal_of(mission, steps)).collect();
        flown = fly(client, goals, stack, options).await?;
    }
    let Outcome { steps, failed, escapes, reloads: hot_reloads, .. } = flown;
    Ok(RunReport { dry_run: options.dry_run, preflight, missions, steps, failed, escapes, hot_reloads })
}

/// The goal of a mission, whose steps are among `steps`.
fn goal_of(mission: &StackedMissionSummary, steps: &[MergedStep]) -> Option<ActiveGoal> {
    let own = steps.iter().filter(|merged| merged.mission_id == mission.id);
    let own: Vec<_> = own.map(|merged| MissionStep::new(merged.step.clone())).collect();
    let goal = mission_to_active_goal(&mission.id, mission.priority, &mission.mission_sha256, &own)?;
    let has_fight_opts = mission.when_attacked.is_some() || mission.max_death_chance.is_some();
    Some(ActiveGoal {
        assignment_id: mission.assignment_id.clone(),
        background: goal.background && !has_fight_opts,
        requires: mission.requires.clone(),
        allowed_scopes: mission.allowed_scopes.clone(),
        when_attacked: mission.when_attacked,
        max_death_chance: mission.max_death_chance,
        avoid_zones: mission.avoid_zones.clone(),
        ..goal
    })
}

/// Runs `steps` once and in turn, without the loop of [`run_mission`]. For tests that script the answers of the game or
/// count what one attempt does.
#[cfg(test)]
pub(crate) async fn run_steps(
    client: &mut impl GhostClient,
    steps: &[MissionStep],
    options: &RunOptions,
) -> Result<RunReport> {
    let preflight = read_safety_snapshot(client, &options.limits).await?;
    let mut done = Vec::new();
    for (idx, MissionStep { step, .. }) in steps.iter().enumerate() {
        let mut options = RunOptions { progress: Arc::default(), ..options.clone() };
        options.limits.indoors = step.is_indoors();
        options.drill_reach_m = steps.get(idx + 1).and_then(|next| next.step.drill_reach_m());
        options.drill_standoff_m = steps.get(idx + 1).and_then(|next| next.step.drill_standoff_m());
        options.has_following_drill = steps[idx + 1..].iter().any(|next| next.step.is_attack_drill());
        options.next_drill_pilot = steps[idx + 1..].iter().find_map(|next| next.step.drill_pilot());
        let detail = Box::pin(execute_step(client, step, preflight.hull_damage, &options)).await?;
        let stop_mission = detail["stop_mission"] == true;
        let (mission, step, status) = (String::new(), step.kind().into(), "ok".into());
        done.push(StepOutcome { mission, index: idx, step, status, detail });
        if stop_mission {
            break;
        }
    }
    let (missions, failed, hot_reloads) = (Vec::new(), Vec::new(), Vec::new());
    Ok(RunReport { dry_run: false, preflight, missions, steps: done, failed, escapes: 0, hot_reloads })
}

/// Makes the future of a step on the heap. Made in `execute_step` itself, those of all kinds of steps would take their
/// room on the stack while any step runs.
pub(crate) fn on_heap<F: Future>(step: impl FnOnce() -> F) -> std::pin::Pin<Box<F>> {
    Box::pin(step())
}

/// Does a step once through the single-authority `GuardedClient` boundary, and returns what it
/// has found.
pub(crate) async fn execute_step(
    client: &mut impl GhostClient,
    step: &Step,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<Value> {
    let defer_combat_signal = matches!(
        step,
        Step::KiteDrill { .. } | Step::Weave { .. } | Step::LeapBursts { .. } | Step::Shield { .. }
    );
    let mut guarded = crate::exec::gate::GuardedClient::new(client, options, defer_combat_signal);
    let result = Box::pin(execute_step_inner(&mut guarded, step, baseline_hull_damage, options)).await;
    if let Some(cut) = guarded.cut_reason() {
        return Err(cut.into_error());
    }
    result
}

async fn execute_step_inner(
    client: &mut impl GhostClient,
    step: &Step,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<Value> {
    let step_options;
    let options = if let Step::WreckRound { avoid_zones, .. } = step
        && !avoid_zones.is_empty()
    {
        let mut opts = options.clone();
        Arc::make_mut(&mut opts.overlay).avoid_zones.extend(avoid_zones.iter().cloned());
        step_options = opts;
        &step_options
    } else {
        options
    };
    let named: Vec<[f64; 3]> = match step {
        Step::Travel { point: Some(point), .. } | Step::Route { point: Some(point), .. } => vec![*point],
        Step::WreckRound { lookouts: Some(lookouts), .. } => lookouts.iter().map(|lookout| lookout.point).collect(),
        _ => Vec::new(),
    };
    if !named.is_empty() && !options.overlay.avoid_zones.is_empty() {
        let ship = client.call("get_ship_state", json!({})).await?;
        let system = ship["solar_system_id"].as_u64().unwrap_or(0);
        named.iter().try_for_each(|point| options.check_destination(system, *point))?;
    }
    let detail = match step {
        // The loop sees to these itself, see `arbiter::lift`.
        Step::Wait { .. } | Step::Recharge { .. } | Step::Craft { .. } | Step::FinishOrders { .. } => {
            bail!("{} takes no flight", step.kind())
        }
        Step::Travel {
            target: Some(target),
            point: _,
            gap,
            shade,
            leap,
        } => {
            let mut ctx = ExecContext::new(baseline_hull_damage, options);
            match resolve_target_settling(client, target, &mut ctx).await {
                Ok(resolved) => {
                    if *shade == Some(true) {
                        let clearance_m = gap.unwrap_or(DEFAULT_SHADE_CLEARANCE_M);
                        let place = compute_anti_sun_shade_point(client, &resolved.ball_id, clearance_m).await?;
                        let mut flown = if *leap == Some(true) {
                            let mut f = on_heap(|| {
                                crate::exec::nav::fly_point_with_leap(
                                    client,
                                    place.shade_point,
                                    POINT_GAP_M,
                                    true,
                                    &mut ctx,
                                )
                            })
                            .await?;
                            f["shade_point"] = json!(place.shade_point);
                            f
                        } else {
                            let flight = on_heap(|| {
                                fly_into_shade(client, place, clearance_m, POINT_GAP_M, &mut ctx)
                            });
                            flight.await?
                        };
                        flown["target_ball_id"] = json!(resolved.ball_id);
                        flown["target_type"] = json!(resolved.type_name);
                        flown
                    } else {
                        on_heap(|| check_place(client, Destination::Object(&resolved.ball_id), &mut ctx)).await?;
                        let mut leapt_hot_object = false;
                        if *leap == Some(true) {
                            let ship = client.call("get_ship_state", json!({})).await?;
                            let here = crate::resolve::parse_vec3(&ship["position"])
                                .ok_or_else(|| anyhow::anyhow!("ship position unavailable"))?;
                            let dest_pos = client
                                .call("get_direction", json!({"ball_id": &resolved.ball_id}))
                                .await
                                .ok()
                                .and_then(|w| crate::resolve::place_told(&w, here))
                                .map(|b| b.center)
                                .ok_or_else(|| {
                                    crate::exec::nav::NoWay(
                                        "leap_required: cannot resolve target coordinates for Leap".into(),
                                    )
                                })?;
                            let _ = crate::exec::nav::fly_point_with_leap(
                                client,
                                dest_pos,
                                gap.unwrap_or(OBJECT_GAP_M).max(500.0),
                                true,
                                &mut ctx,
                            )
                            .await?;
                            leapt_hot_object = true;
                        } else if !options.override_escape
                            && !options.is_fleeing
                            && !ctx.limits.allow_hot_salved_step
                            && resolved.distance_m.is_finite()
                            && resolved.distance_m > 0.0
                            && resolved.distance_m < crate::exec::nav::MULTIHOP_LEAP_MIN_M
                            && let Ok(ship) = client.call("get_ship_state", json!({})).await
                            && let Some(here) = crate::resolve::parse_vec3(&ship["position"])
                        {
                            let real_dest = client
                                .call("get_direction", json!({"ball_id": &resolved.ball_id}))
                                .await
                                .ok()
                                .and_then(|w| crate::resolve::place_told(&w, here))
                                .map(|b| b.center);
                            let dest_est = real_dest
                                .unwrap_or([here[0] + resolved.distance_m, here[1], here[2]]);
                            if let Err(heat_err) =
                                crate::exec::route::check_short_sunlit_flight_heat_with_leap_hint(
                                    client,
                                    here,
                                    dest_est,
                                    "sunlit object travel",
                                    false,
                                    &mut ctx,
                                )
                                .await
                            {
                                let has_leap = resolved.distance_m >= crate::exec::nav::DRILL_LEAP_MIN_M
                                    && client
                                        .call("list_modules", json!({}))
                                        .await
                                        .ok()
                                        .is_some_and(|m| {
                                            ghost_world::wire::parse_fitted_modules(&m).has_online_leap
                                        });
                                if let Some(dest_pos) = real_dest.filter(|_| has_leap) {
                                    let _ = crate::exec::nav::travel_point_hot_leap(
                                        client,
                                        dest_pos,
                                        gap.unwrap_or(OBJECT_GAP_M).max(500.0),
                                        crate::exec::nav::DRILL_LEAP_MIN_M,
                                        &mut ctx,
                                    )
                                    .await?;
                                    leapt_hot_object = true;
                                } else {
                                    return Err(heat_err);
                                }
                            }
                        }
                        let (ball_id, gap_m) = (&resolved.ball_id, gap.unwrap_or(OBJECT_GAP_M));
                        let arrival = match options.drill_reach_m {
                            Some(reach_m) => {
                                on_heap(|| {
                                    fly_into_drill_reach(
                                        client,
                                        ball_id,
                                        gap_m,
                                        gap.is_some(),
                                        reach_m,
                                        options.drill_standoff_m,
                                        baseline_hull_damage,
                                        options,
                                    )
                                })
                                .await?
                            }
                            None => {
                                let arrival = on_heap(|| fly_object_guarded_checked(client, ball_id, gap_m, baseline_hull_damage, options));
                                arrival.await?
                            }
                        };
                        json!({
                            "target_ball_id": resolved.ball_id,
                            "target_type": resolved.type_name,
                            "external_k": arrival.external_k,
                            "leapt_hot_approach": leapt_hot_object,
                        })
                    }
                }
                Err(live_err) => {
                    let ship = client.call("get_ship_state", json!({})).await.unwrap_or_default();
                    let sys_id = ship["solar_system_id"].as_u64().unwrap_or(0);
                    let Some(lm) = crate::resolve::resolve_landmark_fallback(options.atlas.as_ref(), sys_id, target) else {
                        return Err(live_err);
                    };
                    let dest = if *shade == Some(true) {
                        let clearance_m = gap.unwrap_or(DEFAULT_SHADE_CLEARANCE_M);
                        crate::resolve::landmark_anti_sun_point(options.atlas.as_ref(), sys_id, &lm, clearance_m)
                            .unwrap_or(lm.position)
                    } else {
                        lm.position
                    };
                    options.check_destination(sys_id, dest)?;
                    let gap_m = if *shade == Some(true) { POINT_GAP_M } else { gap.unwrap_or(OBJECT_GAP_M) };
                    let mut flown = on_heap(|| {
                        crate::exec::nav::fly_point_with_leap(
                            client,
                            dest,
                            gap_m,
                            *leap == Some(true),
                            &mut ctx,
                        )
                    })
                    .await?;
                    flown["source"] = json!("landmarks");
                    flown["landmark_kind"] = json!(lm.kind);
                    flown["landmark_name"] = json!(lm.name);
                    flown
                }
            }
        }
        Step::Travel {
            point: Some(point),
            gap,
            leap,
            ..
        } => {
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            on_heap(|| {
                crate::exec::nav::fly_point_with_leap(
                    client,
                    *point,
                    gap.unwrap_or(POINT_GAP_M),
                    *leap == Some(true),
                    &mut ctx,
                )
            })
            .await?
        }
        Step::Route { point: Some(point), outside: false, gap } => {
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            on_heap(|| fly_route(client, *point, gap.unwrap_or(POINT_GAP_M), &mut ctx)).await?
        }
        Step::Route { point: None, outside: true, gap } => {
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            on_heap(|| {
                crate::exec::creche::execute_route_outside(
                    client,
                    gap.unwrap_or(POINT_GAP_M),
                    &mut ctx,
                )
            })
            .await?
        }
        Step::Route { .. } => {
            bail!("route requires either point [x, y, z] or outside: true (not both)");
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
            let mut targets: Vec<String> = Vec::new();
            let collect_targets = |reply: &Value, targets: &mut Vec<String>| {
                for o in [&reply["objects"], &reply["entries"]]
                    .into_iter()
                    .filter_map(Value::as_array)
                    .flatten()
                {
                    let within = o["distance"].as_f64().is_none_or(|d| d <= r);
                    if within
                        && o["type_name"]
                            .as_str()
                            .is_some_and(|n| n.eq_ignore_ascii_case(object_type))
                        && let Some(id) = o["ball_id"]
                            .as_str()
                            .map(str::to_owned)
                            .or_else(|| o["ball_id"].as_u64().map(|n| n.to_string()))
                        && !targets.contains(&id)
                    {
                        targets.push(id);
                    }
                }
            };
            collect_targets(&nearby, &mut targets);
            let mut truncated = nearby["truncated"] == true;
            if truncated
                && let Ok(narrowed) = client
                    .call(
                        "list_nearby",
                        json!({"distance": r, "skip_category_ids": [2, 54]}),
                    )
                    .await
            {
                collect_targets(&narrowed, &mut targets);
                truncated = narrowed["truncated"] == true;
            }
            if targets.is_empty()
                && truncated
                && let Ok(no_rocks) = client
                    .call(
                        "list_nearby",
                        json!({"distance": r, "skip_category_ids": [2, 25, 54]}),
                    )
                    .await
            {
                collect_targets(&no_rocks, &mut targets);
                truncated = no_rocks["truncated"] == true;
            }
            if (targets.is_empty() || truncated)
                && let Ok(ov) = client
                    .call("list_overview", json!({"query": object_type, "limit": 200}))
                    .await
            {
                collect_targets(&ov, &mut targets);
            }
            let mut ctx = ExecContext::new(baseline_hull_damage, options);
            ctx.limits.flee_raiders = true;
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
                if object_type.eq_ignore_ascii_case("Salvageable Wreckage")
                    || object_type.eq_ignore_ascii_case("Cuttable Container Debris")
                {
                    bail!(
                        "took no \"{object_type}\": {why} (Salvageable Wreckage / Cuttable Container Debris is cut with `harvest` to produce Debris, not picked up whole or looted)"
                    );
                }
                bail!("took no \"{object_type}\": {why}");
            }
            json!({"type": object_type, "taken": taken, "units": units, "left": left})
        }
        Step::LootNearby {
            object_type,
            radius,
            room,
            keep,
            drop,
        } => {
            let min_room_m3 = room.unwrap_or(0.0);
            let search_radius = radius.unwrap_or(30_000.0);
            let lootable = lootable_within(
                client,
                search_radius,
                wants_cargo_container(object_type.as_deref()),
            )
            .await?;
            let targets = matching_loot_targets(&lootable, object_type.as_deref());
            if targets.is_empty() {
                let mut seen_kinds: Vec<String> = Vec::new();
                let mut cuttable_seen: Option<String> = None;
                for obj in &lootable {
                    let ty = obj["type_name"].as_str().unwrap_or_default();
                    let grp = obj["group_name"].as_str().unwrap_or_default();
                    if ty.is_empty() && grp.is_empty() {
                        continue;
                    }
                    if ty.eq_ignore_ascii_case("Salvageable Wreckage")
                        || grp.eq_ignore_ascii_case("Cuttable Container Debris")
                    {
                        let dist_km = obj["distance"].as_f64().map(|d| d / 1_000.0);
                        cuttable_seen.get_or_insert_with(|| match dist_km {
                            Some(km) => format!("{ty} ({grp}, {km:.1} km)"),
                            None => format!("{ty} ({grp})"),
                        });
                    }
                    if !ty.starts_with("Invisible ") && seen_kinds.len() < 4 {
                        let label = if !ty.is_empty() && !grp.is_empty() {
                            format!("{ty} [{grp}]")
                        } else if !ty.is_empty() {
                            ty.to_owned()
                        } else {
                            grp.to_owned()
                        };
                        if !seen_kinds.contains(&label) {
                            seen_kinds.push(label);
                        }
                    }
                }
                let wanted_desc = object_type
                    .as_deref()
                    .map(|t| format!(" matching \"{t}\""))
                    .unwrap_or_default();
                if let Some(cuttable) = cuttable_seen {
                    bail!(
                        "nothing to loot{wanted_desc} within {:.0} m (saw {cuttable}; Cuttable Container Debris / Salvageable Wreckage must be cut with `harvest` using a laser, not `loot_nearby`)",
                        search_radius
                    );
                }
                if !seen_kinds.is_empty() {
                    bail!(
                        "nothing to loot{wanted_desc} within {:.0} m (nearest non-lootable objects: {})",
                        search_radius,
                        seen_kinds.join(", ")
                    );
                }
                bail!(
                    "nothing to loot{wanted_desc} within {:.0} m (no containers or wrecks in range)",
                    search_radius
                );
            }
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            ctx.limits.flee_raiders = true;
            ctx.keep.add(keep);
            ctx.drop.add(drop);
            let (mut looted, mut left) = (0usize, None);
            let mut loot_refusals = 0usize;
            let total_targets = targets.len();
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
                let loot_started = tokio::time::Instant::now();
                match on_heap(|| crate::exec::dock::loot_with_room(client, &ball_id, min_room_m3, &mut ctx)).await? {
                    Ok(_) => {
                        looted += 1;
                        // Where it lay tells what left it, such as a raider that a drill destroyed there.
                        let at = place_of(client, &ball_id).await.ok().flatten();
                        let (kind, group) = (&object["type_name"], &object["group_name"]);
                        options.log_decision("looted", json!({"ball_id": ball_id, "type": kind, "group": group, "at": at}));
                    }
                    Err(err) => {
                        let why = format!("{err:#}");
                        loot_refusals += 1;
                        options.log_decision("loot_refused", json!({"ball_id": ball_id, "reason": why}));
                        let within = loot_started.elapsed().min(Duration::from_secs(12));
                        if crate::exec::flight::is_cloak_refusal(client, Some(&why), within).is_some() {
                            return Err(err);
                        }
                        left = Some(why);
                    }
                }
            }
            on_heap(|| see_emptied(client, None, &mut ctx)).await?;
            let dropped = on_heap(|| crate::exec::dock::drop_unwanted(client, false, &mut ctx)).await?;
            if total_targets > 0 && looted == 0 && loot_refusals > 0 {
                let why = left.as_deref().unwrap_or("loot refused");
                bail!("looted nothing from {total_targets} container(s): {why}");
            }
            json!({"type": object_type, "looted": looted, "dropped": dropped, "left": left})
        }
        Step::CanPut { items, require_friend, clear_m } => {
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            ctx.limits.flee_raiders = true;
            on_heap(|| execute_can_put(client, items, require_friend.unwrap_or(true), *clear_m, &mut ctx)).await?
        }
        Step::CanTake { ball_id } => {
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            ctx.limits.flee_raiders = true;
            on_heap(|| execute_can_take(client, ball_id.as_deref(), &mut ctx)).await?
        }
        Step::Travel {
            target: None,
            point: None,
            ..
        } => bail!("travel has neither target nor point"),
        Step::Shade { radius, clearance } => {
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            on_heap(|| seek_shade(client, *radius, *clearance, &mut ctx)).await?
        }
        Step::Use { item_type } => {
            let result = use_item(client, item_type).await?;
            if item_type.eq_ignore_ascii_case("Thermal Salve") {
                options.log_decision("salve", json!({"goal_id": options.active_goal_id, "type": item_type}));
            }
            json!({"type": item_type, "result": result})
        }
        Step::CreateCrown { memory_ids } => execute_create_crown(client, memory_ids, options).await?,
        Step::CrownShell {
            module,
            item_id,
            crown_id,
        } => execute_crown_shell(client, module.as_ref(), *item_id, *crown_id, options).await?,
        Step::Refuel {
            amount,
            fuel_type,
            floor_kg,
            to_kg,
        } => {
            let mut ctx = ExecContext::new(baseline_hull_damage, options);
            let wanted = FuelWanted {
                amount: *amount,
                fuel_type: fuel_type.as_deref(),
                floor_kg: *floor_kg,
                to_kg: *to_kg,
                ..FuelWanted::default()
            };
            on_heap(|| execute_refuel(client, wanted, options, Some(&mut ctx))).await?
        }
        Step::SetModuleOnline { module, online } => {
            let mut ctx = ExecContext::new(baseline_hull_damage, options);
            on_heap(|| execute_set_module_online(client, module, *online, &mut ctx)).await?
        }
        Step::LoadCharge { module, charge, charges, only_empty } => {
            let mut ctx = ExecContext::new(baseline_hull_damage, options);
            on_heap(|| {
                crate::exec::fit::execute_load_charge(
                    client,
                    module,
                    charge.as_deref(),
                    charges,
                    *only_empty,
                    &mut ctx,
                )
            })
            .await?
        }
        Step::RenameShip { name } => execute_rename_ship(client, name).await?,
        Step::Shield { up, beside_parked } => {
            let mut ctx = ExecContext::new(baseline_hull_damage, options);
            if !*up && *beside_parked == Some(true) {
                ctx.limits.beside_parked = true;
            }
            on_heap(|| execute_shield(client, *up, &mut ctx)).await?
        }
        Step::Dock { target, take, stay, connect } => {
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            on_heap(|| crate::exec::dock::execute_dock(client, target, *take, *stay, *connect, &mut ctx)).await?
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
        Step::Install {
            module_type,
            from_module,
            section_id,
            spot,
        } => {
            let mut ctx = ExecContext::new(baseline_hull_damage, options);
            on_heap(|| {
                execute_install(
                    client,
                    module_type.as_deref(),
                    from_module.as_ref(),
                    *section_id,
                    spot.as_ref(),
                    &mut ctx,
                )
            })
            .await?
        }
        Step::InstallExterior {
            module_type,
            facing,
            section_id,
            spot,
        } => {
            let mut ctx = ExecContext::new(baseline_hull_damage, options);
            on_heap(|| {
                execute_install_exterior(
                    client,
                    module_type,
                    facing.as_deref(),
                    *section_id,
                    spot.as_ref(),
                    &mut ctx,
                )
            })
            .await?
        }
        Step::MoveModule {
            module,
            section_id,
            spot,
        } => {
            let mut ctx = ExecContext::new(baseline_hull_damage, options);
            on_heap(|| execute_move_module(client, module, *section_id, spot.as_ref(), &mut ctx)).await?
        }
        Step::DeliverSection {
            module,
            section_id,
            connector_id,
            item_connector,
            rotation,
        } => {
            let mut ctx = ExecContext::new(baseline_hull_damage, options);
            on_heap(|| {
                execute_deliver_section(
                    client,
                    module,
                    *section_id,
                    *connector_id,
                    *item_connector,
                    *rotation,
                    &mut ctx,
                )
            })
            .await?
        }
        Step::DetachSection {
            section_id,
            module_id,
            connector_id,
            confirm,
            expected_sections_leaving,
            expected_section_ids,
            allow_groups_lost,
            allow_links_cut,
        } => {
            let mut ctx = ExecContext::new(baseline_hull_damage, options);
            let params = crate::exec::fit::DetachSectionParams {
                section_id: *section_id,
                module_id: *module_id,
                connector_id: *connector_id,
                confirm: *confirm,
                expected_sections_leaving: *expected_sections_leaving,
                expected_section_ids,
                allow_groups_lost: *allow_groups_lost,
                allow_links_cut: *allow_links_cut,
            };
            on_heap(|| execute_detach_section(client, &params, &mut ctx)).await?
        }
        Step::LinkModules {
            source,
            target,
            swap_off,
        } => {
            let mut ctx = ExecContext::new(baseline_hull_damage, options);
            on_heap(|| execute_link_modules(client, source, target, swap_off.as_ref(), &mut ctx)).await?
        }
        Step::UnlinkModules { source, target } => {
            let mut ctx = ExecContext::new(baseline_hull_damage, options);
            on_heap(|| execute_unlink_modules(client, source, target, &mut ctx)).await?
        }
        Step::MoveCargo {
            item_type,
            item_id,
            container_id,
            container,
            quantity,
        } => {
            let mut ctx = ExecContext::new(baseline_hull_damage, options);
            on_heap(|| {
                execute_move_cargo(
                    client,
                    item_type.as_deref(),
                    *item_id,
                    *container_id,
                    container.as_deref(),
                    *quantity,
                    &mut ctx,
                )
            })
            .await?
        }
        Step::MergeSection {
            ball_id,
            max_exterior,
            allow_overloaded,
        } => {
            let mut ctx = ExecContext::new(baseline_hull_damage, options);
            on_heap(|| {
                execute_merge_section(
                    client,
                    ball_id.as_deref(),
                    *max_exterior,
                    *allow_overloaded,
                    &mut ctx,
                )
            })
            .await?
        }
        Step::Uninstall {
            module_type,
            module_id,
        } => {
            let mut ctx = ExecContext::new(baseline_hull_damage, options);
            on_heap(|| execute_uninstall(client, module_type.as_deref(), *module_id, &mut ctx)).await?
        }
        Step::Cast {
            gate_to,
            point,
            target_id,
            refuel,
            along,
        } => {
            let options = &RunOptions { along: along.clone(), ..options.clone() };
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
        Step::LaidCast { system, point, size_ls, along, beside_parked, one_way, min_chance } => {
            let mut ctx = ExecContext::new(baseline_hull_damage, options);
            if *beside_parked == Some(true) {
                ctx.limits.beside_parked = true;
            }
            on_heap(|| {
                execute_laid_cast(
                    client,
                    system.as_deref(),
                    *point,
                    *size_ls,
                    along,
                    *one_way == Some(true),
                    *min_chance,
                    &mut ctx,
                )
            })
            .await?
        }
        Step::DuoCast { role, partner, gate_to, point, target_id, refuel, gap_m, wait_s } => {
            let mut ctx = ExecContext::new(baseline_hull_damage, options);
            let params = crate::exec::duo_cast::DuoCastParams {
                role: *role,
                partner,
                gate_to: gate_to.as_deref(),
                point: *point,
                target_id: *target_id,
                refuel: *refuel == Some(true),
                gap_m: *gap_m,
                wait_s: *wait_s,
            };
            on_heap(|| crate::exec::duo_cast::execute_duo_cast(client, &params, &mut ctx)).await?
        }
        Step::WaitPeer {
            peer,
            mission,
            fail_on_peer_error,
            within_m,
            at_rest,
            system,
            timeout_s,
        } => {
            let mut ctx = ExecContext::new(baseline_hull_damage, options);
            let params = crate::exec::wait_peer::WaitPeerParams {
                peer,
                mission: mission.as_deref(),
                fail_on_peer_error: *fail_on_peer_error == Some(true),
                within_m: *within_m,
                at_rest: *at_rest == Some(true),
                system: system.as_deref(),
                timeout_s: timeout_s.unwrap_or(crate::exec::wait_peer::DEFAULT_WAIT_PEER_TIMEOUT_S),
            };
            on_heap(|| crate::exec::wait_peer::execute_wait_peer(client, &params, &mut ctx)).await?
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
        Step::Acquire { item, count, fit, loot, room, max_rounds } => {
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            Box::pin(crate::exec::bootstrap::execute_acquire(
                client,
                item,
                count.unwrap_or(1),
                fit.unwrap_or(false),
                loot.unwrap_or(false),
                *room,
                max_rounds.unwrap_or(crate::exec::bootstrap::DEFAULT_ACQUIRE_MAX_ROUNDS),
                &mut ctx,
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
        Step::ScanAround {
            scanner_id,
            point,
            direction,
            angle_deg,
        } => {
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            on_heap(|| {
                crate::exec::scan::execute_scan_around(
                    client,
                    *scanner_id,
                    *point,
                    *direction,
                    *angle_deg,
                    &mut ctx,
                )
            })
            .await?
        }
        Step::Look { range_m } => {
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            on_heap(|| crate::exec::scan::execute_look(client, *range_m, &mut ctx)).await?
        }
        Step::Inspect { command, arguments } => {
            crate::exec::scan::execute_inspect(client, command, arguments, options).await?
        }
        Step::CastQuote { system, point, target_id, lanterns } => {
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            on_heap(|| {
                crate::exec::scan::execute_cast_quote(
                    client, *system, *point, *target_id, *lanterns, &mut ctx,
                )
            })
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
        Step::CrecheExit { outfit, require_leap, take_all } => {
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            on_heap(|| {
                crate::exec::creche::execute_creche_exit(
                    client,
                    outfit.unwrap_or(true),
                    require_leap.unwrap_or(false),
                    take_all.unwrap_or(false),
                    &mut ctx,
                )
            })
            .await?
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
            keep,
            drop,
            standoff_m,
            refuel,
            fuel_floor_kg,
            min_fd_per_min,
            cast_over_m,
            nearby_m,
            scanner_id,
            // The daemon flies the round again.
            repeat: _,
            clear,
            // Already merged into `options.overlay.avoid_zones` above.
            avoid_zones: _,
        } => {
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            ctx.keep.add(keep);
            ctx.drop.add(drop);
            let params = crate::exec::wreck::WreckRoundParams {
                lookouts: lookouts.as_deref(),
                return_to: *return_to,
                room: *room,
                standoff_m: *standoff_m,
                refuel: *refuel,
                fuel_floor_kg: *fuel_floor_kg,
                min_fd_per_min: *min_fd_per_min,
                cast_over_m: *cast_over_m,
                nearby_m: *nearby_m,
                scanner_id: *scanner_id,
                clear: clear.as_deref(),
            };
            on_heap(|| crate::exec::wreck::execute_wreck_round(client, &params, &mut ctx)).await?
        }
        Step::KiteDrill {
            weapon,
            types,
            ship,
            frail_only,
            target_ball_id,
            max_shots,
            max_kills,
            kills_wanted,
            loot_kills,
            room,
            slug_speed_mps,
            leap_backoff,
            offline_after,
            abort_other_m,
            break_on_lock,
            follow_lead,
            alternate_follow_lead,
            launch_s,
            alternate_launch_s,
            unarmed,
            max_ship_mps,
            cross_mps,
            moves,
            hop_trigger_m,
            min_range_m,
            max_range_m,
            move_up_m,
            watch_s,
            pilot,
            hunt_players,
            min_hours,
            hunt,
            lookouts,
            pack,
            repeat,
            between_wrecks,
            opportunistic,
            max_death_chance,
            spar,
        } => {
            use crate::exec::combat;
            if let Some(limit) = *max_death_chance
                && (!limit.is_finite() || !(0.0..=crate::group_fire::MAX_ORDER_DEATH_CHANCE).contains(&limit))
            {
                bail!(
                    "kite_drill max_death_chance must be between 0.0 and {}, got {limit}",
                    crate::group_fire::MAX_ORDER_DEATH_CHANCE
                );
            }
            if *hunt_players == Some(true) {
                if pilot.is_some() || spar.is_some() || *unarmed == Some(true) || ship.is_some() || target_ball_id.is_some() {
                    bail!("kite_drill with hunt_players cannot also set pilot, spar, unarmed, ship, or target_ball_id");
                }
                if !types.is_empty() || !kills_wanted.is_empty() || frail_only.is_some() {
                    bail!("kite_drill with hunt_players cannot also set types, kills_wanted, or frail_only");
                }
                if let Some(spots) = lookouts {
                    anyhow::ensure!(!spots.is_empty(), "kite_drill lookouts must not be empty when set");
                    for (i, spot) in spots.iter().enumerate() {
                        anyhow::ensure!(
                            spot.point.iter().all(|c| c.is_finite()),
                            "kite_drill lookouts[{i}].point must have finite coordinates"
                        );
                    }
                }
                if let Some(p) = pack {
                    anyhow::ensure!(
                        !p.members.is_empty() && p.members.iter().all(|m| !m.trim().is_empty()),
                        "kite_drill pack.members must contain non-empty member names"
                    );
                }
            } else if lookouts.is_some() {
                bail!("kite_drill lookouts requires hunt_players: true");
            } else if pack.is_some() {
                bail!("kite_drill pack requires hunt_players: true");
            } else if *repeat == Some(true) || *between_wrecks == Some(true) {
                bail!("kite_drill repeat and between_wrecks require hunt_players: true");
            }
            if *opportunistic == Some(true)
                && (pilot.is_none()
                    || *unarmed == Some(true)
                    || *hunt_players == Some(true)
                    || spar.is_some()
                    || ship.is_some())
            {
                bail!("kite_drill opportunistic requires an armed kite_drill with pilot");
            }
            if *hunt_players == Some(true) || *opportunistic == Some(true) {
                if let Some(h) = *min_hours
                    && (!h.is_finite() || h < 0.0)
                {
                    bail!("kite_drill min_hours must be finite and >= 0, got {h}");
                }
                if let Some(roster) = hunt {
                    for (who, &hours) in &roster.pilot_hours {
                        if !hours.is_finite() || hours < 0.0 {
                            bail!("kite_drill hunt.pilot_hours[{who:?}] must be finite and >= 0, got {hours}");
                        }
                    }
                }
            } else {
                if min_hours.is_some() {
                    bail!("kite_drill min_hours requires hunt_players: true or opportunistic: true");
                }
                if hunt.is_some() {
                    bail!("kite_drill hunt requires hunt_players: true or opportunistic: true");
                }
            }
            if let Some(pilot_id) = *pilot {
                if pilot_id == 0 {
                    bail!("kite_drill pilot must be a non-zero character number");
                }
                if spar.is_some() {
                    bail!("kite_drill cannot set both pilot and spar");
                }
                if !types.is_empty() || !kills_wanted.is_empty() || frail_only.is_some() {
                    bail!("kite_drill with pilot cannot also set types, kills_wanted, or frail_only");
                }
            }
            step.validate_kite_drill_ship()?;
            let default_reach_m = combat::default_drill_reach_m(weapon.as_deref());
            let max_range_m = max_range_m.unwrap_or(default_reach_m);
            let is_beam_target = weapon.as_deref().is_some_and(combat::target_is_beam_weapon);
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            let frail_only = *frail_only == Some(true);
            // A drill that counts the kills wanted of each kind shoots at those kinds when no others are named.
            let types = if types.is_empty() { kills_wanted.keys().cloned().collect() } else { types.clone() };
            let types = types.iter().filter(|kind| !frail_only || is_weak_raider(kind));
            let params = combat::KiteDrillParams {
                weapon: weapon.as_deref().cloned().unwrap_or_else(|| ModuleTarget::ByName("Railgun".into())),
                allowed_types: &types.cloned().collect::<Vec<_>>(),
                ship: ship.as_deref(),
                target_ball_id: target_ball_id.as_deref(),
                max_shots: max_shots.unwrap_or(if is_beam_target { combat::DEFAULT_BEAM_MAX_SHOTS as u32 } else { 5 }) as usize,
                max_kills: *max_kills,
                kills_wanted,
                loot_kills: loot_kills.unwrap_or(
                    *hunt_players == Some(true)
                        && (options.allowed_scopes.is_empty()
                            || options.allowed_scopes.iter().any(|s| s == "cargo")),
                ),
                room_m3: room.unwrap_or(0.0),
                min_range_m: hop_trigger_m.or(*min_range_m).filter(|_| *leap_backoff != Some(false)),
                max_range_m,
                move_up_m: move_up_m.unwrap_or(if is_beam_target {
                    2.0 * max_range_m.max(combat::DRILL_MAX_RANGE_M)
                } else {
                    2.0 * max_range_m
                }),
                watch: watch_s.and_then(|s| Duration::try_from_secs_f64(s).ok()).unwrap_or(match (spar, pilot, *hunt_players == Some(true)) {
                    (Some(_), _, _) => Duration::from_secs(60),
                    (None, Some(_), _) => Duration::from_secs(5),
                    (None, None, true) => Duration::from_secs(15),
                    (None, None, false) => Duration::ZERO,
                }),
                slug_speed_mps: slug_speed_mps.unwrap_or(combat::DEFAULT_SLUG_SPEED_MPS),
                abort_other_m: *abort_other_m,
                break_on_lock: *break_on_lock == Some(true),
                follow_lead: *follow_lead == Some(true),
                alternate_follow_lead: *alternate_follow_lead == Some(true),
                launch_s: launch_s.unwrap_or(combat::LAUNCH_S),
                alternate_launch_s: *alternate_launch_s,
                unarmed: *unarmed == Some(true),
                max_ship_mps: max_ship_mps.unwrap_or(if moves.is_some() { f64::INFINITY } else { combat::CRUISE_MPS }),
                cross_mps: *cross_mps,
                moves: moves.as_deref().map(|lines| combat::helm::drill_strategy(lines)).transpose()?,
                offline_after: *offline_after,
                pilot: *pilot,
                hunt_players: *hunt_players == Some(true),
                min_hours: *min_hours,
                hunt: hunt.as_deref(),
                lookouts: lookouts.as_deref(),
                pack: pack.as_deref(),
                repeat: *repeat == Some(true),
                between_wrecks: *between_wrecks == Some(true),
                opportunistic: *opportunistic == Some(true),
                spar: spar.as_ref().map(|spar| combat::SparParams {
                    with: &spar.with,
                    pilot: &spar.pilot,
                    max_hits: spar.max_hits.unwrap_or(3) as usize,
                    min_target_hull: spar.min_hull,
                    max_slug_damage: spar.max_slug_damage,
                }),
            };
            ctx.limits.flees_locks |= params.break_on_lock && params.ship.is_none();
            if let Some(limit) = *max_death_chance {
                ctx.limits.max_death_chance = limit;
            }
            on_heap(|| combat::execute_kite_drill(client, &params, &mut ctx)).await?
        }
        Step::Weave { spar, consent_s, watch_s, weave_deg, slug_speed_mps } => {
            use crate::exec::weave;
            let seconds = |s: Option<f64>, default: f64| Duration::try_from_secs_f64(s.unwrap_or(default)).unwrap_or_default();
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            let params = weave::WeaveParams {
                with: &spar.with,
                pilot: &spar.pilot,
                min_hull: spar.min_hull,
                max_hits: spar.max_hits.unwrap_or(3) as usize,
                max_slug_damage: spar.max_slug_damage,
                consent: seconds(*consent_s, 60.0),
                watch: seconds(*watch_s, 600.0),
                weave_deg: weave_deg.unwrap_or(30.0),
                slug_speed_mps: slug_speed_mps.unwrap_or(crate::exec::combat::DEFAULT_SLUG_SPEED_MPS),
            };
            on_heap(|| weave::execute_weave(client, &params, &mut ctx)).await?
        }
        Step::LeapBursts { bursts_s, repeats, throttles, clear_m } => {
            use crate::exec::bursts;
            let bursts_s = bursts_s.clone().unwrap_or_else(|| vec![0.25, 0.5, 1.0]);
            let throttles = throttles.clone().unwrap_or_else(|| vec![1.0, 0.0]);
            if bursts_s.iter().any(|burst_s| !(burst_s.is_finite() && *burst_s > 0.0)) {
                bail!("leap_bursts needs bursts_s above 0 s");
            }
            if throttles.iter().any(|throttle| !(-0.25..=1.0).contains(throttle)) {
                bail!("leap_bursts needs throttles from -0.25 to 1");
            }
            let (repeats, clear_m) = (repeats.unwrap_or(3), clear_m.unwrap_or(30_000.0));
            let params = bursts::BurstParams { bursts_s, repeats, throttles, clear_m };
            let mut ctx = crate::exec::ExecContext::new(baseline_hull_damage, options);
            on_heap(|| bursts::execute_leap_bursts(client, &params, &mut ctx)).await?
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

    Ok(detail)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::exec::gun_game::Npc;
    use crate::exec::leap_game::{LeapGame, THEIRS};
    use crate::resolve::{add, norm, sub};
    use crate::step::parse_mission_str;
    use gmind_client::MockClient;

    #[tokio::test]
    async fn only_the_daemon_flies_a_round_that_repeats() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        let steps = r#"[{"do": "undock"}, {"do": "wreck_round", "lookouts": [{"point": [9e9, 0, 0]}], "repeat": true}]"#;
        let steps = parse_mission_str(steps).unwrap();
        let refused = run_mission(&mut client, &steps, &RunOptions::default()).await.unwrap_err();
        let refused = format!("{refused:#}");
        assert!(refused.contains("step 1 (wreck_round) repeats, which only the daemon does"), "{refused}");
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
                {"do": "wait", "seconds": 1, "reason": "hold_in_shade", "until": "timer_elapsed"}
            ]"#,
        )
        .unwrap();

        let report = run_mission(
            &mut client,
            &steps,
            &RunOptions {
                dry_run: false,
                client_pid: None,
            character_name: None,
            last_can_ball_id: Arc::new(std::sync::Mutex::new(None)),
            jettison_times: Arc::new(std::sync::Mutex::new(std::collections::VecDeque::new())),
            last_sunlit_k: Arc::new(std::sync::Mutex::new(None)),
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
    async fn a_travel_to_a_ship_before_a_drill_ends_within_the_drills_reach_once_no_leap_drives_the_ship() {
        let travel = r#"{"do": "travel", "target": "4242", "gap": 10000.0}"#;
        let drill = r#"{"do": "kite_drill", "types": ["Caird"], "max_range_m": 20000.0}"#;
        let mut flown = Vec::new();
        for (from_m, then) in [(60_000.0, None), (60_000.0, Some(drill)), (21_000.0, None), (21_000.0, Some(drill))] {
            let mut game = LeapGame::new([ROCK[0] - from_m, 0.0, 0.0], ROCK, 0.0);
            // A Frail Mycena that the game has listed since before the travel.
            let feral = Npc { seen_s: Some(-10.0), ..Npc::new("4242", "Frail Mycena", ROCK) };
            (game.npcs, game.sunny_k) = (vec![feral], 200.0);
            let steps = then.map_or(format!("[{travel}]"), |then| format!("[{travel}, {then}]"));
            let _ = run_steps(&mut game, &parse_mission_str(&steps).unwrap(), &RunOptions::default()).await;
            flown.push((norm(sub(ROCK, game.position)), game.flown_from.len()));
        }
        // From 60 km the Leap ends inside the drill's 20 km reach with no sublight crawl after it (1 flight leg).
        // From 21 km the ship is only 1.5 km outside reach, so it closes to 500 m inside reach on engines.
        let [(alone_m, _), (drilled_m, drilled), (near_m, _), (near_drilled_m, _)] = flown[..] else { panic!() };
        assert!((9_900.0..10_200.0).contains(&alone_m), "{flown:?}");
        assert!((9_900.0..19_500.0).contains(&drilled_m), "{flown:?}");
        assert_eq!(drilled, 1, "travel before drill must not crawl on engines after Leap: {flown:?}");
        assert!((9_900.0..10_100.0).contains(&near_m) && (19_400.0..19_600.0).contains(&near_drilled_m), "{flown:?}");
        // A rock is no ship, and a travel to it goes all the way also before a drill.
        let mut game = beside_a_rock([0.6, 0.0, 0.8], 60_000.0);
        let fly = format!(r#"[{{"do": "travel", "target": {{"category": "Asteroid"}}, "gap": 300.0}}, {drill}]"#);
        let _ = run_steps(&mut game, &parse_mission_str(&fly).unwrap(), &RunOptions::default()).await;
        let left_m = norm(sub(ROCK, game.position)) - 1_000.0;
        assert!((left_m - 300.0).abs() < 60.0, "{left_m:.0} m left");
    }

    #[tokio::test(start_paused = true)]
    async fn a_travel_to_a_ship_before_a_drill_leaps_to_drill_standoff_instead_of_on_top_of_target() {
        let travel_no_gap = r#"{"do": "travel", "target": "4242"}"#;
        let cases: &[(&str, &str, std::ops::RangeInclusive<f64>)] = &[
            (
                "moves keep 40 km with leave < 30 km",
                r#"{"do": "kite_drill", "types": ["Caird"], "max_range_m": 45000.0, "moves": ["when distance < 30 km: leave", "otherwise: keep 40 km"]}"#,
                37_500.0..=44_500.0,
            ),
            (
                "moves leave floor only (< 30 km)",
                r#"{"do": "kite_drill", "types": ["Caird"], "max_range_m": 45000.0, "moves": ["when distance < 30 km: leave", "otherwise: hold"]}"#,
                34_500.0..=41_500.0,
            ),
            (
                "min_range_m 25 km without moves",
                r#"{"do": "kite_drill", "types": ["Caird"], "max_range_m": 45000.0, "min_range_m": 25000.0}"#,
                32_500.0..=39_500.0,
            ),
            (
                "no gap and no moves still stays inside firing range instead of 500 m",
                r#"{"do": "kite_drill", "types": ["Caird"], "max_range_m": 45000.0}"#,
                38_500.0..=44_500.0,
            ),
        ];
        for (label, drill, expected_m) in cases {
            let mut game = LeapGame::new([ROCK[0] - 150_000.0, 0.0, 0.0], ROCK, 0.0);
            let feral = Npc { seen_s: Some(-10.0), ..Npc::new("4242", "Frail Mycena", ROCK) };
            (game.npcs, game.sunny_k) = (vec![feral], 200.0);
            let steps = parse_mission_str(&format!("[{travel_no_gap}, {drill}]")).unwrap();
            let _ = run_steps(&mut game, &steps, &RunOptions::default()).await;
            let dist_m = norm(sub(ROCK, game.position));
            assert!(
                expected_m.contains(&dist_m),
                "{label}: expected arrival in {expected_m:?}, got {dist_m:.0} m"
            );
        }
    }

    #[tokio::test(start_paused = true)]
    async fn attack_travel_leaps_into_standoff_without_sublight_crawl_from_55km_and_49km() {
        let travel = r#"{"do": "travel", "target": "4242"}"#;
        let drill = r#"{"do": "kite_drill", "types": ["Caird"], "max_range_m": 45000.0, "moves": ["when distance < 30 km: leave", "otherwise: keep 40 km"]}"#;
        let steps = parse_mission_str(&format!("[{travel}, {drill}]")).unwrap();
        for from_m in [55_000.0, 49_000.0] {
            let mut game = LeapGame::new([ROCK[0] - from_m, 0.0, 0.0], ROCK, 0.0);
            let feral = Npc { seen_s: Some(-10.0), ..Npc::new("4242", "Frail Mycena", ROCK) };
            (game.npcs, game.sunny_k) = (vec![feral], 200.0);
            let opts = RunOptions {
                drill_reach_m: steps[1].step.drill_reach_m(),
                drill_standoff_m: steps[1].step.drill_standoff_m(),
                ..RunOptions::default()
            };
            execute_step(&mut game, &steps[0].step, 0.0, &opts).await.unwrap();
            let dist_m = norm(sub(ROCK, game.position));
            assert!(
                (37_000.0..=44_500.0).contains(&dist_m),
                "from {from_m:.0} m: landed at {dist_m:.0} m"
            );
            assert!(
                game.time_s < 25.0,
                "from {from_m:.0} m: expected fast Leap without sublight crawl, took {:.1} s",
                game.time_s
            );
        }
    }

    #[tokio::test(start_paused = true)]
    async fn go_home_before_attack_drill_ends_loosely_and_stops_when_target_pilot_is_listed() {
        // 1. go_home with a following drill ends loosely (~12 km) after a fast Leap instead of crawling 60 s to 50 m.
        let dest = [ROCK[0] + 24_000.0, 0.0, 0.0];
        let mut game = LeapGame::new(ROCK, dest, 0.0);
        game.sunny_k = 20.0;
        let step = Step::GoHome {
            system_id: Some(30_000_001),
            system_name: None,
            point: Some(dest),
            refuel: false,
            shade: true,
        };
        let opts = RunOptions { has_following_drill: true, ..RunOptions::default() };
        execute_step(&mut game, &step, 0.0, &opts).await.unwrap();
        let left_m = norm(sub(dest, game.position));
        assert!(left_m <= 13_000.0, "expected loose arrival within ~12 km, left {left_m:.0} m");
        assert!(game.time_s < 25.0, "expected no 60 s sublight crawl, took {:.1} s", game.time_s);

        // 2. When the upcoming kite_drill's target pilot is already listed, go_home returns immediately without flying the point leg.
        let mut game = LeapGame::new(ROCK, dest, 0.0);
        game.sunny_k = 20.0;
        game.players = vec![("TargetPilot", [ROCK[0] + 60_000.0, 0.0, 0.0], [0.0; 3])];
        let target_pid = crate::exec::leap_game::pilot_id("TargetPilot");
        let opts = RunOptions {
            has_following_drill: true,
            next_drill_pilot: Some(target_pid),
            ..RunOptions::default()
        };
        execute_step(&mut game, &step, 0.0, &opts).await.unwrap();
        assert_eq!(game.position, ROCK, "go_home must not spend time flying to point when target pilot is already listed");
        assert!(game.time_s < 5.0, "took {:.1} s", game.time_s);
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
            (game.blocked, game.sun_k, game.sunny_k) = (usize::MAX, 300.0, 300.0);
            let fly = parse_mission_str(&format!("[{{{step}}}]")).unwrap();
            let failed = run_steps(&mut game, &fly, &RunOptions::default()).await.unwrap_err();
            assert!(format!("{failed:#}").contains("blocked: something is in the way"), "{step}: {failed:#}");
            assert_eq!(game.flown_from.len(), orders, "{step}, {distance_m} m");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn no_travel_leads_to_a_raider_who_brings_corruption() {
        let to_the_rock = r#""do": "travel", "target": {"category": "Asteroid"}, "gap": 300.0"#;
        let to_a_point = r#""do": "travel", "point": [500000.0, 0.0, 2000.0]"#;
        for (kind, is_refused) in [("Armilla", true), ("Caird", false)] {
            for (step, distance_m) in
                [(to_the_rock, 60_000.0), (to_the_rock, 8_000.0), (to_a_point, 60_000.0), (to_a_point, 8_000.0)]
            {
                let mut game = beside_a_rock([0.0, 0.0, 1.0], distance_m);
                game.raiders = vec![(kind, add(ROCK, [0.0, 9_000.0, 0.0]), [0.0; 3])];
                let fly = parse_mission_str(&format!("[{{{step}}}]")).unwrap();
                let flown = run_mission(&mut game, &fly, &RunOptions::default()).await;
                let why = flown.as_ref().err().map(|err| format!("{err:#}")).unwrap_or_default();
                assert_eq!(
                    why.contains("raiders are too close to it: estimate only (no hit): if every"),
                    is_refused,
                    "{kind}, {step}: {why}"
                );
                let found = (flown.is_err(), !game.flown_from.is_empty());
                assert_eq!(found, (is_refused, !is_refused), "{kind}, {step}, {distance_m} m: {why}");
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn no_travel_leads_to_an_object_in_an_avoid_zone() {
        let zone = AvoidZone { name: "Ambush".into(), solar_system_id: None, position: ROCK, radius_m: 30_000.0 };
        let opts = RunOptions::out_of(vec![zone]);
        for more in [r#""gap": 300.0"#, r#""shade": true"#] {
            let mut game = beside_a_rock([0.6, 0.0, 0.8], 60_000.0);
            let fly = format!(r#"[{{"do": "travel", "target": {{"category": "Asteroid"}}, {more}}}]"#);
            let refused = run_mission(&mut game, &parse_mission_str(&fly).unwrap(), &opts).await.unwrap_err();
            assert!(format!("{refused:#}").contains("Ambush"), "{refused:#}");
            assert_eq!((game.flown_from.len(), game.engaged.len()), (0, 0));
        }
    }

    #[tokio::test]
    async fn a_route_flies_to_its_point() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        client.set_default(
            "get_temperature",
            json!({"external": 90.0, "internal": 120.0, "overheat_at": 500.0}),
        );
        client.set_default(
            "get_vitals",
            json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 210.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
        );

        let steps = parse_mission_str(
            r#"[
                {"do": "route", "point": [10500.0, 200.0, 0.0], "gap": 40}
            ]"#,
        )
        .unwrap();

        let report = run_steps(
            &mut client,
            &steps,
            &RunOptions {
                poll_interval: Duration::ZERO,
                ..RunOptions::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(report.steps.len(), 1);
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
            let done = run_steps(&mut game, &parse_mission_str(&step).unwrap(), &RunOptions::default()).await;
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

        let report = run_steps(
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
    async fn harvest_finds_its_laser_by_type_and_completes() {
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

        let steps = parse_mission_str(
            r#"[
                {"do": "harvest", "kind": "Bone", "stock": 1000, "yields": {"Lampblack": 800}, "max_cuts": 2, "cut_s": 1}
            ]"#,
        )
        .unwrap();
        let report = run_steps(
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

    #[tokio::test]
    async fn travel_falls_back_to_landmarks_json_when_out_of_view_and_prefers_live_when_visible() {
        let mut atlas = ghost_world::Atlas::default();
        let table: ghost_world::LandmarksTable = serde_json::from_value(json!({
            "schema_version": 1,
            "updated_ms": 1_700_000_000_000u64,
            "systems": {
                "30000001": {
                    "name": "SYS-TEST",
                    "landmarks": [
                        {"kind": "sun", "name": "Star", "position": [0.0, 0.0, 0.0]},
                        {"kind": "station", "name": "Supply Station", "position": [10_500.0, 0.0, 0.0], "radius_m": 400.0}
                    ]
                }
            }
        }))
        .unwrap();
        atlas.merge_landmarks(&table);

        // 1. Out of live view (list_nearby + list_overview empty) -> resolves via landmarks.json.
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        client.set_default(
            "get_ship_state",
            json!({"in_space": true, "solar_system_id": 30_000_001, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
        );
        client.set_default("list_nearby", json!({"objects": []}));
        client.set_default("list_overview", json!({"objects": []}));
        let steps = parse_mission_str(
            r#"[{"do": "travel", "target": {"type": "Supply Station"}, "gap": 100}]"#,
        )
        .unwrap();
        let report = run_mission(
            &mut client,
            &steps,
            &RunOptions {
                atlas: Some(atlas.clone()),
                poll_interval: Duration::ZERO,
                ..RunOptions::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(report.steps[0].detail["source"], json!("landmarks"));
        assert_eq!(report.steps[0].detail["point"], json!([10_500.0, 0.0, 0.0]));

        // 2. When live list_nearby reports the station, fresh live telemetry wins over landmarks.json.
        let mut live_client = MockClient::new();
        seed_safe_space(&mut live_client);
        live_client.set_default(
            "get_ship_state",
            json!({"in_space": true, "solar_system_id": 30_000_001, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
        );
        live_client.set_default(
            "list_nearby",
            json!({"objects": [{"ball_id": "live-st-1", "type_name": "Supply Station", "category_name": "Structure", "distance": 1_200.0}]}),
        );
        let live_report = run_mission(
            &mut live_client,
            &steps,
            &RunOptions {
                atlas: Some(atlas),
                poll_interval: Duration::ZERO,
                ..RunOptions::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(live_report.steps[0].detail["target_ball_id"], json!("live-st-1"));
        assert!(live_report.steps[0].detail.get("source").is_none());
    }

    #[tokio::test(start_paused = true)]
    async fn loot_nearby_with_zero_targets_fails_clearly_and_hints_harvest_for_cuttable_debris() {
        let mut client = MockClient::new();
        seed_safe_space(&mut client);
        client.set_default(
            "list_nearby",
            json!({"objects": [{
                "ball_id": "9001",
                "type_name": "Salvageable Wreckage",
                "group_name": "Cuttable Container Debris",
                "category_name": "Asteroid",
                "distance": 67_202.0
            }]}),
        );
        client.set_default("list_overview", json!({"objects": []}));
        let steps = parse_mission_str(r#"[{"do": "loot_nearby", "radius": 100000}]"#).unwrap();
        let err = execute_step(
            &mut client,
            &steps[0].step,
            0.0,
            &RunOptions {
                poll_interval: Duration::ZERO,
                ..RunOptions::default()
            },
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(err.contains("nothing to loot"), "{err}");
        assert!(err.contains("Salvageable Wreckage"), "{err}");
        assert!(err.contains("harvest"), "{err}");
    }

}
