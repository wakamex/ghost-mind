//! Single-owner tick-driven controller and resource arbiter for `gmind daemon run`.
//!
//! Architecture grounded in Simplex / Predictive Safety Filters, TCAS II priority override,
//! NASA F Prime heartbeat watchdogs, Kleppmann lease fencing, and level-triggered reconciliation:
//!
//! - One owner loop executes every tick (<= 500 ms backstop, woken immediately by Pipe 1
//!   `EventSignals` Notify). No background task cancels imperative futures or races on the lease.
//! - Each tick runs in strict priority order:
//!   1. Observe (`read_live_tick_batch` + cached static occluders/suns/modules + 3D player coords),
//!   2. P0 Safety Shield (`EscapeMode` re-evaluated from live `WorldState` every tick, never blocking),
//!   3. P1 Manual Stop (`control_file` checked on every tick, aborting/skipping crafting immediately),
//!   4. P2..PN Active Goals (`tick(&ArbiterWorld) -> Propose | Done | Blocked`),
//!   5. Deterministic `arbitrate()` accepting at most ONE command per `ResourceSlot` per tick so
//!      foreground flight (`HullMotion`) and background crafting (`Printer(key)`) execute genuinely
//!      concurrently while higher priorities always win resource conflicts.
//! - Level-triggered persistence (`ArbiterState` in `daemon_state.json`) stores only what cannot be
//!   observed from live space: active goals, completed mission keys, delivered/batch counts, active
//!   printer job bindings, and a `PendingIntent` fence around non-idempotent commands.

use crate::daemon::{
    CHARACTER_SHEET_POLL_INTERVAL, CharacterSheetTracker, ContactTracker, DAEMON_CONTROLLER_ID, DAEMON_LEASE_TTL_S, DaemonConfig,
    DaemonReport, DaemonStatus, EventSignals, LeaseHeartbeat, clear_control_file, dispatch_hooks,
    extract_system_security, now_ms, park_requested, passive_cast, stop_requested,
    summarize_scan_signatures, swap_requested, write_daemon_status,
};
use crate::duel::{
    DuelAction, DuelAssessment, DuelPolicy, InFightLensTracker, evaluate_duel_gate,
    normalize_attacker_name,
};
use crate::exec::combat::{NO_TARGET, SHOT_MIN_CAP_MJ, shoot_back};
use crate::exec::craft::start_job;
use crate::exec::dock::undock;
use crate::exec::fit::fit_collected;
use crate::exec::laid_cast::LEFT_BEHIND;
use crate::exec::leap::{LeapLeg, LegState};
use crate::exec::nav::{
    DetourQuery, DetourReply, MULTIHOP_LEAP_MIN_M, ensure_within_travel, flight_end, order_flight,
};
use crate::exec::pace::SOON;
use crate::exec::wreck::NextRound;
use crate::fuel::{
    FUEL_HEADROOM_LOG_INTERVAL, RECIPE_FIELD_FUEL_ID, RECIPE_OXIDISER_ID, compute_fuel_headroom,
};
use crate::guard::{
    LASER_KILL_RANGE_M, cast_away, close_armed_attacker_needs_leap_first, next_escape_seed,
    open_range_escape_point, recent_escape_points, record_recent_escape_point,
    seed_recent_escape_points, should_cast_for_escape, should_cast_out_of_heat,
    vary_away_escape_point,
};
use crate::machines::MachineWork;
use crate::mission::mission_sha256;
use crate::overlay::{LocalOverlay, load_overlay_from, overlay_written};
use crate::resolve::{SHADE_GAP_M, anti_sun_point, parse_vec3};
use crate::runner::{
    CAUGHT_BY_OTHERS, RunOptions, execute_step_with_guard_resume, find_cargo_item, is_no_active_job_error,
};
use crate::safety::{
    CRAFT_PARKED_SPEED_MPS, CRAFT_VERIFIED_SHADE_K, SafetyLimits, SafetySnapshot,
    Fight, StaggeredPollCache, build_live_world_state_from_tick, company_in, craft_player_hold,
    evaluate_backup_decision, hull_base, is_cast_plotted, is_system_loading, read_live_tick_batch,
    stays_in_shade,
};
use crate::stack::load_stacked_missions_from_file;
use crate::step::{ModuleTarget, Step, Target};
use anyhow::{Context, Result, anyhow};
use ghost_world::atlas::Atlas;
use ghost_world::cast::ESCAPE_LEAP_MIN_CAP_MJ;
use ghost_world::safety_filter::{
    BACKUP_LEAP_MIN_DISTANCE_M, BackupPlan, BackupPrimitive, ChainState, ProposedAction,
    RECENT_ESCAPE_MEMORY_S, RiskEnvelope, SafetyCalibration, SafetyDecision, WorldState, chain,
    evaluate_safety_filter,
};
use ghost_world::shapes::{Vec3, norm, sub};
use gmind_client::GhostClient;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use tokio::time::Instant;

/// Minimum fuel bay level (kg) before the idle/P1 fuel guard automatically refuels from cargo.
pub const FUEL_GUARD_LOW_KG: f64 = 150.0;
/// Minimum combined bay + cargo fuel reserve (kg) below which `decision/fuel_low` is emitted.
pub const FUEL_CAST_RESERVE_KG: f64 = 500.0;
/// Maximum consecutive command failures before the arbiter drops a failing mission goal and
/// emits `decision/goal_failed`. A goal is dropped sooner when another try cannot go better.
pub const MAX_GOAL_CONSECUTIVE_FAILURES: u32 = 5;
/// How far the place of a flight may move until it is another flight. Where a body stands is read better the
/// slower the ship gets, and each new order starts the flight anew.
const SAME_FLIGHT_M: f64 = 5.0;

/// The printer that the daemon makes fuel in.
pub(crate) const FUEL_PRINTER: &str = "type:emergency printer";

/// The last failure of a goal, to tell whether another try can go better.
pub(crate) struct GoalFailure {
    attempts: u32,
    /// When the last attempt began (Unix ms).
    started_ms: u64,
    error: String,
    /// `EventSignals::changes` at the time.
    changes: u64,
    position: Option<Vec3>,
}

impl GoalFailure {
    /// Whether this is the failure `before` over again, with the ship where it was and nothing new
    /// around it.
    fn repeats(&self, before: &Self) -> bool {
        let still = match (self.position, before.position) {
            (Some(now), Some(then)) => norm(sub(now, then)) < 100.0,
            _ => false,
        };
        // Reasons that pass with time, without anything the game tells us about.
        let passing = [
            "cooldown", "busy", "toohot", "notenoughenergy", "capacitor", "cannot cast now",
            "flightkeysheld", "control_", "loading", "in space", "timeout", "aborted", "preempted",
        ];
        let error = self.error.to_ascii_lowercase();
        still
            && self.changes == before.changes
            && self.error == before.error
            && !passing.iter().any(|reason| error.contains(reason))
    }
}

/// Exclusive ship-local resource slot arbitrated on each tick.
/// At most one command may claim each slot per tick.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "slot", rename_all = "snake_case")]
pub enum ResourceSlot {
    /// Guided movement, Leap engagement, stopping, docking, undocking.
    HullMotion,
    /// Mining beams and cutting lasers.
    MinerOrWeapon,
    /// Cast drive plotting, committing, and aborting.
    CastSlot,
    /// One onboard printer or refinery, keyed by module ID.
    Printer { key: String },
    /// Cargo loot, take, deposit, or transfer operations.
    CargoTransfer,
    /// Ship power, thermal/psyche consumables, hull rename.
    ShipSystem,
}

/// Non-blocking single-tick command proposed by P0 safety or a prioritized goal.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum ShipCommand {
    Stop,
    SetShipPower {
        powered: bool,
    },
    CastAbort,
    CancelDocking,
    UseConsumable {
        type_name: String,
    },
    FlyToPoint {
        point: Vec3,
        distance: f64,
        go_around: bool,
        activate_leap: bool,
        /// Whether the ship is to find shade there.
        into_shade: bool,
    },
    DeactivateLeap,
    CastToPoint {
        point: Vec3,
    },
    /// Emergency escape cast via `guard::cast_away` (300/200 Gm cold open space with auto-refuel,
    /// then safe atlas shades > 1 Gm, then `list_cast_targets`).
    EscapeCast,
    StartCraft {
        machine_key: String,
        recipe_id: u64,
        runs: u32,
        keep: Vec<String>,
    },
    CollectCraft {
        machine_key: String,
        recipe_id: u64,
        fit: bool,
    },
    StartMining {
        target_ball_id: String,
    },
    StopMining,
    /// Policy-gated defensive engagement (`lock_target` + `select_target` + `activate_module`), or with a weapon
    /// that the pilot aims, one shot along a lead when the weapon can fire (`fire_weapon`).
    /// Only emitted when `fight_back` is explicitly enabled and `DuelAssessment::gate_pass` holds.
    EngageTarget {
        target_ball_id: String,
        weapon_module_id: Value,
    },
    Undock,
    Refuel {
        amount: Option<u64>,
        fuel_type: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        to_kg: Option<f64>,
    },
    JumpGate {
        target_ball_id: Option<String>,
        gate_to: Option<String>,
    },
    /// Delegated execution of a rich multi-phase step (such as `WreckRound`, `KiteDrill`,
    /// `ScoutSystem`, `Backtrack`, `CrecheExit`, `InstallExterior`, `LootNearby`, `TakeNearby`)
    /// reusing the modular executors under `crate::exec` with guard, stop, and signal checks.
    ExecuteStep {
        step: Box<Step>,
        parked_ok: Option<usize>,
        /// The wrecks that a round leaves out.
        known_wrecks: Vec<String>,
    },
}

/// One candidate command submitted to the arbiter for this tick.
#[derive(Debug, Clone, PartialEq)]
pub struct CommandProposal {
    /// Strict precedence: `0` = P0 Safety Shield, `1` = P1 Manual Stop, `2+` = mission priority + 1.
    pub priority: u8,
    pub goal_id: String,
    pub resource: ResourceSlot,
    pub command: ShipCommand,
    pub reason: String,
    /// When `Some`, records a durable `PendingIntent` in `daemon_state.json` around non-idempotent
    /// commands (`start_job`, `deposit`, `transfer`) before sending the RPC.
    pub non_idempotent_op: Option<String>,
}

/// Result of evaluating one non-blocking goal against live `ArbiterWorld`.
#[derive(Debug, Clone, PartialEq)]
pub enum GoalTick {
    /// Zero or more non-blocking commands to submit to the arbiter on this tick.
    Propose(Vec<CommandProposal>),
    /// Goal is satisfied according to live world state (level-triggered completion).
    Done,
    /// Goal is waiting on a precondition (cooldown, busy printer, recharge) and yields free slots.
    Blocked(String),
}

/// Observed state of one onboard industry printer/refinery.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IndustryJobState {
    Idle,
    Running,
    Ready,
}

/// Live observed slot for one fitted printer/refinery.
#[derive(Debug, Clone, PartialEq)]
pub struct IndustrySlot {
    pub module_id: Value,
    pub type_name: String,
    pub state: IndustryJobState,
    /// Recipe of the job in the slot, if it holds one.
    pub recipe_id: Option<u64>,
}

impl IndustrySlot {
    /// What an order to this machine takes up, by whichever name it calls the machine.
    fn resource(&self) -> ResourceSlot {
        ResourceSlot::Printer { key: self.module_id.to_string() }
    }
}

/// Immutable canonical world snapshot built once at the start of every arbiter tick.
#[derive(Debug, Clone)]
pub struct ArbiterWorld {
    pub tick: u64,
    pub now_ms: u64,
    pub snap: SafetySnapshot,
    pub ws: WorldState,
    pub chain_state: ChainState,
    pub industry: HashMap<String, IndustrySlot>,
    pub cargo_counts: HashMap<String, u64>,
    pub fitted_leap_id: Option<Value>,
    pub fitted_miner_id: Option<Value>,
    pub fitted_weapon_id: Option<Value>,
    pub fitted_weapon_range_m: f64,
    /// Whether the pilot aims that weapon, which then fires with `fire_weapon`.
    pub fitted_weapon_aimed: bool,
    pub has_cast_gear: bool,
    pub craft_held_reason: Option<String>,
    /// Whether a step has the ship, so that a goal can only work the machines. What this says of the ship is from
    /// before that step.
    pub ship_is_busy: bool,
    pub active_duel_assessment: Option<DuelAssessment>,
}

/// Evaluates the live uncertainty-band duel policy against the active combat attacker (if any),
/// sharing one deterministic attacker-selection and Bayesian posterior update path between the
/// live arbiter loop and offline `wire_replay`.
pub fn assess_live_duel(
    policy: &DuelPolicy,
    now_ms: u64,
    snap: &SafetySnapshot,
    ws: &WorldState,
    tracker: &InFightLensTracker,
) -> Option<DuelAssessment> {
    let under_combat = !snap.aggressors.is_empty()
        || ws.threats.under_active_fire
        || ws.threats.attacking_me
        || ws.threats.hull_damage_rose
        || tracker.last_attacker_display().is_some();
    if !under_combat {
        return None;
    }

    let ship_choice = snap
        .aggressors
        .iter()
        .filter(|s| !s.npc)
        .min_by(|a, b| a.distance_m.total_cmp(&b.distance_m))
        .or_else(|| {
            let last = tracker.last_attacker_display()?;
            snap.all_players.iter().find(|p| {
                normalize_attacker_name(&p.name).eq_ignore_ascii_case(last)
            })
        })
        .or_else(|| {
            if ws.threats.under_active_fire || ws.threats.hull_damage_rose {
                snap.all_players
                    .iter()
                    .filter(|p| p.distance_m <= 50_000.0)
                    .min_by(|a, b| a.distance_m.total_cmp(&b.distance_m))
            } else {
                None
            }
        });

    let (attacker_name, attacker_ball_id, range_m) = if let Some(s) = ship_choice {
        let name = if !s.name.trim().is_empty() {
            Some(s.name.clone())
        } else {
            tracker.last_attacker_display().map(str::to_owned)
        };
        (name, Some(s.ball_id.clone()), s.distance_m)
    } else {
        let last = tracker.last_attacker_display()?;
        let fallback_range = ws.threats.nearest_player_m.unwrap_or(5_000.0);
        (Some(last.to_owned()), None, fallback_range)
    };

    let hull_frac =
        ((snap.hull_hp - snap.hull_damage).max(0.0) / snap.hull_hp.max(1.0)).clamp(0.0, 1.0);
    let hits = tracker.hits_for(attacker_name.as_deref());
    Some(evaluate_duel_gate(
        policy,
        now_ms,
        attacker_name.as_deref(),
        attacker_ball_id,
        hits,
        range_m,
        hull_frac,
    ))
}

/// The slot of a printer or refinery by its key, as [`ArbiterWorld::find_printer`] takes it.
pub(crate) fn find_slot<'a>(slots: &'a HashMap<String, IndustrySlot>, machine_key: &str) -> Option<&'a IndustrySlot> {
    if let Some(slot) = slots.get(machine_key) {
        return Some(slot);
    }
    let lower = machine_key.to_ascii_lowercase();
    if let Some(wanted_type) = lower.strip_prefix("type:") {
        return slots.values().find(|s| s.type_name.to_ascii_lowercase().contains(wanted_type));
    }
    if let Some(wanted_id) = lower.strip_prefix("id:") {
        return slots.values().find(|s| {
            s.module_id
                .as_u64()
                .map(|n| n.to_string())
                .or_else(|| s.module_id.as_str().map(str::to_owned))
                .is_some_and(|id| id == wanted_id)
        });
    }
    slots.values().find(|s| s.type_name.to_ascii_lowercase().contains(&lower))
}

impl ArbiterWorld {
    /// Whether the ship has power and cannot move, as while its Displacement Shield is up. It can still cast when only
    /// its engine is offline.
    fn is_held_still(&self) -> bool {
        self.ws.ship_powered && self.snap.cannot_move()
    }

    /// Looks up a fitted printer/refinery by normalized machine key (`type:<name>` or `id:<id>`).
    pub fn find_printer(&self, machine_key: &str) -> Option<&IndustrySlot> {
        find_slot(&self.industry, machine_key)
    }

    /// The shade points of live occluders and those of the atlas, nearest first.
    fn shade_points(&self) -> Vec<Vec3> {
        let Some(here) = self.snap.position else {
            return Vec::new();
        };
        let sun = self.ws.sun_pos;
        let rocks = self.ws.occluders.iter().filter(|occ| !occ.is_decor);
        let live = rocks.filter_map(|occ| {
            occ.exact_shade_point.or_else(|| anti_sun_point(occ.pos, occ.radius_m, sun, 60.0))
        });
        let known = live.chain(self.ws.atlas_shades.iter().copied());
        let mut points: Vec<Vec3> = known.filter(|point| !self.ws.gives_no_shade(*point)).collect();
        points.sort_by(|a, b| norm(sub(*a, here)).total_cmp(&norm(sub(*b, here))));
        points
    }

    /// Best known shade point from live occluders or atlas shades.
    pub fn nearest_shade_point(&self) -> Option<Vec3> {
        self.shade_points().first().copied()
    }

    /// The nearest shade point that the players around the ship leave safe enough to stay at.
    pub fn place_to_rest(&self, limits: &SafetyLimits) -> Option<Vec3> {
        let company = company_in(&self.ws, &self.snap, limits);
        let is_safe = |place: &Vec3| company.as_ref().is_none_or(|c| !c.danger_at(*place).must_leave());
        self.shade_points().into_iter().find(is_safe)
    }
}

/// Level-triggered non-blocking goal kinds lifted from `.gmind` / `.json` missions or direct specs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum GoalKind {
    /// Fly into verified shade (`external_k < max_external_k`). Done immediately if already shaded.
    SeekShade { max_external_k: f64 },
    /// Fly to a 3D coordinate within `gap_m`.
    FlyToPoint { point: Vec3, gap_m: f64 },
    /// Wait until ship capacitor reaches `target_mj` (yields free printer slots while waiting).
    RechargeCap { target_mj: f64 },
    /// Hold until `until_ms` (Unix ms), yielding free printer slots while waiting.
    WaitUntil {
        #[serde(default)]
        duration_ms: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        until_ms: Option<u64>,
    },
    /// Mine until `cargo_counts[resource_name] + delivered >= target_qty`.
    HarvestQuota {
        resource_name: String,
        target_qty: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target_ball_id: Option<String>,
    },
    /// Background craft + collect loop on one onboard printer (`target_batches` runs).
    CraftOrder {
        machine_key: String,
        recipe_id: u64,
        runs: u32,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        keep: Vec<String>,
        target_batches: u32,
        #[serde(default)]
        completed_batches: u32,
        /// Set while a batch this goal started is in the printer. Any other job found there is
        /// collected without counting.
        #[serde(default)]
        batch_started: bool,
        #[serde(default)]
        fit: bool,
    },
    /// Undock into space (done when `!ws.docked && snap.in_space`).
    Undock,
    /// Level-triggered refuel: done when `completed` or `snap.fuel >= target_kg`.
    Refuel {
        target_kg: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        explicit_to_kg: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        amount: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fuel_type: Option<String>,
        #[serde(default)]
        completed: bool,
    },
    /// Level-triggered wait/collect until all fitted onboard printers are idle.
    FinishOrders,
    /// Single-shot consumable usage (`Thermal Salve`, `Psyche Inoculation`, etc.).
    UseItem {
        item_type: String,
        #[serde(default)]
        completed: bool,
    },
    /// Certified Stargate jump: done once `snap.solar_system_id` leaves `origin_system_id`.
    JumpGate {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target_ball_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        gate_to: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        origin_system_id: Option<u64>,
    },
    /// Certified Cast to a 3D coordinate.
    CastToPoint {
        point: Vec3,
        #[serde(default)]
        completed: bool,
    },
    /// Specialized mission step delegated cleanly to `execute_step_with_guard_resume` so 100% of
    /// all 27 typed mission steps lift into `ActiveGoal` with zero silent drops.
    DelegatedStep {
        step: Box<Step>,
        #[serde(default)]
        completed: bool,
        /// Optional per-step parked-player count exception (`MissionStep.risk.parked_ok`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        parked_ok: Option<usize>,
        /// When a wreck round that repeats flies again, once the first one is over.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        next: Option<NextRound>,
    },
    /// Ordered sequence of level-triggered sub-goals lifted from a mission file.
    Sequence {
        steps: Vec<GoalKind>,
        #[serde(default)]
        cursor: usize,
    },
}

/// One prioritized active goal tracked by the arbiter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActiveGoal {
    pub id: String,
    pub priority: u8,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mission_sha256: Option<String>,
    /// True for background craft goals that survive non-attack foreground drops.
    #[serde(default)]
    pub background: bool,
    pub goal: GoalKind,
}

impl ActiveGoal {
    /// Non-blocking per-tick evaluation of this goal against live `ArbiterWorld`.
    pub fn tick(
        &mut self,
        world: &ArbiterWorld,
        delivered: &BTreeMap<String, u64>,
        options: &RunOptions,
    ) -> GoalTick {
        let arbiter_prio = self.priority.saturating_add(1).max(2);
        tick_goal_kind(
            &self.id,
            arbiter_prio,
            &mut self.goal,
            world,
            delivered,
            options,
        )
    }

    /// Whether it is at a step that comes back for as long as it is on the stack.
    fn repeats(&self) -> bool {
        matches!(current_step(&self.goal), Some(GoalKind::DelegatedStep { step, .. }) if step.repeats())
    }

    /// Its next round, once it has flown one.
    fn next_round(&self) -> Option<&NextRound> {
        match current_step(&self.goal) {
            Some(GoalKind::DelegatedStep { next, .. }) => next.as_ref(),
            _ => None,
        }
    }

    /// Whether its last round had to end early and the ship has not come home from it yet.
    fn comes_home(&self) -> bool {
        self.next_round().is_some_and(|next| next.ended_early.is_some())
    }

    /// When its next round is due (Unix ms), if it waits for that and leaves the ship to the other goals until then.
    pub(crate) fn rests_until(&self, solar_system_id: Option<u64>) -> Option<u64> {
        let next = self.next_round()?;
        (!next.is_due(now_ms(), solar_system_id.unwrap_or(next.solar_system_id))).then_some(next.due_ms)
    }

    /// How many steps of its mission are done.
    pub(crate) fn steps_done(&self) -> usize {
        match self.goal {
            GoalKind::Sequence { cursor, .. } => cursor,
            _ => 0,
        }
    }
}

fn tick_goal_kind(
    goal_id: &str,
    priority: u8,
    kind: &mut GoalKind,
    world: &ArbiterWorld,
    delivered: &BTreeMap<String, u64>,
    options: &RunOptions,
) -> GoalTick {
    let needs_ship = !matches!(kind, GoalKind::CraftOrder { .. } | GoalKind::FinishOrders | GoalKind::Sequence { .. });
    if world.ship_is_busy && needs_ship {
        return GoalTick::Blocked("another goal's step has the ship".into());
    }
    match kind {
        GoalKind::SeekShade { max_external_k } => {
            if world.snap.external_k < *max_external_k {
                return GoalTick::Done;
            }
            if let Some(point) = world.place_to_rest(&options.limits) {
                let here = world.snap.position.unwrap_or(point);
                let dist = norm(sub(point, here));
                let activate_leap = should_use_leap(world, dist);
                GoalTick::Propose(vec![CommandProposal {
                    priority,
                    goal_id: goal_id.to_owned(),
                    resource: ResourceSlot::HullMotion,
                    command: ShipCommand::FlyToPoint {
                        point,
                        distance: SHADE_GAP_M,
                        go_around: !activate_leap,
                        activate_leap,
                        into_shade: true,
                    },
                    reason: format!("seek shade {:.0} m away", dist),
                    non_idempotent_op: None,
                }])
            } else {
                GoalTick::Blocked("no shade occluder in range".into())
            }
        }
        GoalKind::FlyToPoint { point, gap_m } => {
            let Some(here) = world.snap.position else {
                return GoalTick::Blocked("ship position unavailable".into());
            };
            let dist = norm(sub(*point, here));
            if dist <= *gap_m + 50.0 {
                return GoalTick::Done;
            }
            // Optional timed local collision/octree detour hook.
            let mut leg_target = *point;
            if let Some(ref hook) = options.detour_hook
                && let Ok(reply) = hook.query(&DetourQuery {
                    solar_system_id: world.snap.solar_system_id,
                    from: here,
                    to: *point,
                    ship_radius_m: world.ws.ship_radius_m.max(28.0),
                    surroundings: None,
                })
            {
                match reply {
                    DetourReply::Clear => {}
                    DetourReply::Shut => {
                        return GoalTick::Blocked("detour hook reported corridor shut".into());
                    }
                    DetourReply::LeapVia { point: via } => {
                        leg_target = via;
                    }
                    DetourReply::RockPath { waypoints } => {
                        if let Some(&first_wp) = waypoints.first() {
                            leg_target = first_wp;
                        }
                    }
                }
            }
            let leg_dist = norm(sub(leg_target, here));
            let activate_leap = should_use_leap(world, leg_dist);
            GoalTick::Propose(vec![CommandProposal {
                priority,
                goal_id: goal_id.to_owned(),
                resource: ResourceSlot::HullMotion,
                command: ShipCommand::FlyToPoint {
                    point: leg_target,
                    distance: *gap_m,
                    go_around: !activate_leap,
                    activate_leap,
                    into_shade: false,
                },
                reason: format!("fly to waypoint ({:.0} m remaining)", dist),
                non_idempotent_op: None,
            }])
        }
        GoalKind::RechargeCap { target_mj } => {
            if world.snap.capacitor >= *target_mj {
                return GoalTick::Done;
            }
            if !world.snap.is_shaded(options.limits.sunlit_k)
                && let Some(point) = world.place_to_rest(&options.limits)
            {
                return GoalTick::Propose(vec![CommandProposal {
                    priority,
                    goal_id: goal_id.to_owned(),
                    resource: ResourceSlot::HullMotion,
                    command: ShipCommand::FlyToPoint {
                        point,
                        distance: SHADE_GAP_M,
                        go_around: true,
                        activate_leap: false,
                        into_shade: true,
                    },
                    reason: "move to shade while recharging capacitor".into(),
                    non_idempotent_op: None,
                }]);
            }
            GoalTick::Blocked(format!(
                "recharging capacitor {:.1}/{:.1} MJ",
                world.snap.capacitor, target_mj
            ))
        }
        GoalKind::WaitUntil {
            duration_ms,
            until_ms,
        } => {
            let deadline = *until_ms.get_or_insert_with(|| world.now_ms.saturating_add(*duration_ms));
            if world.now_ms >= deadline {
                GoalTick::Done
            } else {
                GoalTick::Blocked(format!(
                    "waiting {:.1} s",
                    deadline.saturating_sub(world.now_ms) as f64 / 1000.0
                ))
            }
        }
        GoalKind::HarvestQuota {
            resource_name,
            target_qty,
            target_ball_id,
        } => {
            let key = resource_name.to_ascii_lowercase();
            let in_hold = world.cargo_counts.get(&key).copied().unwrap_or(0);
            let done_qty = delivered.get(&key).copied().unwrap_or(0);
            if in_hold.saturating_add(done_qty) >= *target_qty {
                return GoalTick::Done;
            }
            let Some(bid) = target_ball_id.as_deref() else {
                return GoalTick::Blocked(format!("no target ball resolved for {resource_name}"));
            };
            // Certify StartMining through ghost-world beam corridor checks before firing.
            let target_pos = world
                .ws
                .occluders
                .iter()
                .find(|o| o.ball_id == bid)
                .map(|o| o.pos);
            let cal = SafetyCalibration::default();
            let decision = evaluate_safety_filter(
                &world.ws,
                &ProposedAction::StartMining {
                    target_ball_id: bid.to_owned(),
                    target_pos,
                },
                &cal,
            );
            if !matches!(decision, SafetyDecision::Allow { .. }) {
                return GoalTick::Blocked(format!("mining {bid} blocked by safety certifier"));
            }
            GoalTick::Propose(vec![CommandProposal {
                priority,
                goal_id: goal_id.to_owned(),
                resource: ResourceSlot::MinerOrWeapon,
                command: ShipCommand::StartMining {
                    target_ball_id: bid.to_owned(),
                },
                reason: format!(
                    "harvest {resource_name} ({}/{target_qty})",
                    in_hold + done_qty
                ),
                non_idempotent_op: None,
            }])
        }
        GoalKind::CraftOrder {
            machine_key,
            recipe_id,
            runs,
            keep,
            target_batches,
            completed_batches,
            batch_started,
            fit,
        } => {
            if *completed_batches >= *target_batches {
                return GoalTick::Done;
            }
            let Some(slot) = world.find_printer(machine_key) else {
                return GoalTick::Blocked(format!("printer {machine_key} not found"));
            };
            // Only what this goal has made is fitted, and not under a step that flies the ship.
            let fit = *fit && *batch_started;
            match slot.state {
                IndustryJobState::Ready if fit && world.ship_is_busy => {
                    GoalTick::Blocked("another goal's step has the ship".into())
                }
                IndustryJobState::Ready => {
                    let recipe_id = slot.recipe_id.unwrap_or(*recipe_id);
                    GoalTick::Propose(vec![CommandProposal {
                        priority,
                        goal_id: goal_id.to_owned(),
                        resource: slot.resource(),
                        command: ShipCommand::CollectCraft {
                            machine_key: machine_key.clone(),
                            recipe_id,
                            fit,
                        },
                        reason: format!("collect ready recipe {recipe_id} on {machine_key}"),
                        non_idempotent_op: Some(format!("collect_output:{machine_key}:{recipe_id}")),
                    }])
                }
                IndustryJobState::Running => {
                    GoalTick::Blocked(format!("printer {machine_key} busy"))
                }
                IndustryJobState::Idle => {
                    if let Some(ref hold) = world.craft_held_reason {
                        return GoalTick::Blocked(format!("craft held: {hold}"));
                    }
                    GoalTick::Propose(vec![CommandProposal {
                        priority,
                        goal_id: goal_id.to_owned(),
                        resource: slot.resource(),
                        command: ShipCommand::StartCraft {
                            machine_key: machine_key.clone(),
                            recipe_id: *recipe_id,
                            runs: *runs,
                            keep: keep.clone(),
                        },
                        reason: format!(
                            "start craft recipe {recipe_id} x{runs} on {machine_key} ({}/{target_batches})",
                            *completed_batches + 1
                        ),
                        non_idempotent_op: Some(format!("start_job:{machine_key}:{recipe_id}")),
                    }])
                }
            }
        }
        GoalKind::Undock => {
            if !world.ws.docked && world.snap.in_space {
                return GoalTick::Done;
            }
            GoalTick::Propose(vec![CommandProposal {
                priority,
                goal_id: goal_id.to_owned(),
                resource: ResourceSlot::HullMotion,
                command: ShipCommand::Undock,
                reason: "undock into space".into(),
                non_idempotent_op: None,
            }])
        }
        GoalKind::Refuel {
            target_kg,
            explicit_to_kg,
            amount,
            fuel_type,
            completed,
        } => {
            if *completed {
                return GoalTick::Done;
            }
            let Some(fuel_kg) = world.snap.fuel else {
                return GoalTick::Blocked("fuel level unknown".into());
            };
            if fuel_kg >= *target_kg {
                return GoalTick::Done;
            }
            GoalTick::Propose(vec![CommandProposal {
                priority,
                goal_id: goal_id.to_owned(),
                resource: ResourceSlot::ShipSystem,
                command: ShipCommand::Refuel {
                    amount: *amount,
                    fuel_type: fuel_type.clone(),
                    to_kg: *explicit_to_kg,
                },
                reason: format!("refuel {fuel_kg:.0}/{target_kg:.0} kg"),
                non_idempotent_op: Some("refuel".into()),
            }])
        }
        GoalKind::FinishOrders => {
            if let Some((key, slot)) = world
                .industry
                .iter()
                .find(|(_, s)| s.state == IndustryJobState::Ready)
            {
                return GoalTick::Propose(vec![CommandProposal {
                    priority,
                    goal_id: goal_id.to_owned(),
                    resource: slot.resource(),
                    command: ShipCommand::CollectCraft {
                        machine_key: key.clone(),
                        recipe_id: slot.recipe_id.unwrap_or(0),
                        fit: false,
                    },
                    reason: format!("finish_orders collect ready output on {}", slot.type_name),
                    non_idempotent_op: Some(format!("collect_output:{key}")),
                }]);
            }
            if world
                .industry
                .values()
                .any(|s| s.state == IndustryJobState::Running)
            {
                return GoalTick::Blocked("waiting for running industry jobs".into());
            }
            GoalTick::Done
        }
        GoalKind::UseItem {
            item_type,
            completed,
        } => {
            if *completed {
                return GoalTick::Done;
            }
            GoalTick::Propose(vec![CommandProposal {
                priority,
                goal_id: goal_id.to_owned(),
                resource: ResourceSlot::ShipSystem,
                command: ShipCommand::UseConsumable {
                    type_name: item_type.clone(),
                },
                reason: format!("use {item_type}"),
                non_idempotent_op: Some(format!("use_item:{item_type}")),
            }])
        }
        GoalKind::JumpGate {
            target_ball_id,
            gate_to,
            origin_system_id,
        } => {
            let origin = *origin_system_id.get_or_insert(world.snap.solar_system_id);
            if origin != 0 && world.snap.solar_system_id != 0 && world.snap.solar_system_id != origin
            {
                return GoalTick::Done;
            }
            let cal = SafetyCalibration::default();
            let decision = evaluate_safety_filter(&world.ws, &ProposedAction::Jump, &cal);
            if !matches!(decision, SafetyDecision::Allow { .. }) {
                return GoalTick::Blocked("jump blocked by ghost-world safety certifier".into());
            }
            GoalTick::Propose(vec![CommandProposal {
                priority,
                goal_id: goal_id.to_owned(),
                resource: ResourceSlot::HullMotion,
                command: ShipCommand::JumpGate {
                    target_ball_id: target_ball_id.clone(),
                    gate_to: gate_to.clone(),
                },
                reason: format!(
                    "jump stargate {}",
                    gate_to
                        .as_deref()
                        .or(target_ball_id.as_deref())
                        .unwrap_or("nearest")
                ),
                non_idempotent_op: Some("jump".into()),
            }])
        }
        GoalKind::CastToPoint { point, completed } => {
            if *completed {
                return GoalTick::Done;
            }
            let cal = SafetyCalibration::default();
            let decision = evaluate_safety_filter(
                &world.ws,
                &ProposedAction::CastCommit {
                    target_pos: Some(*point),
                    landing_spread_m: 1_500.0,
                    nearest_atlas_cover_m: None,
                    second_atlas_cover_m: None,
                    dest_external_k: world.ws.sunlit_external_k,
                },
                &cal,
            );
            if !matches!(decision, SafetyDecision::Allow { .. }) {
                return GoalTick::Blocked("cast blocked by ghost-world safety certifier".into());
            }
            GoalTick::Propose(vec![CommandProposal {
                priority,
                goal_id: goal_id.to_owned(),
                resource: ResourceSlot::CastSlot,
                command: ShipCommand::CastToPoint { point: *point },
                reason: "certified cast to point".into(),
                non_idempotent_op: Some("cast_commit".into()),
            }])
        }
        GoalKind::DelegatedStep {
            step,
            completed,
            parked_ok,
            next,
        } => {
            if *completed {
                return GoalTick::Done;
            }
            let resource = match step.as_ref() {
                Step::LootNearby { .. } | Step::TakeNearby { .. } => ResourceSlot::CargoTransfer,
                Step::Install { .. }
                | Step::InstallExterior { .. }
                | Step::Uninstall { .. }
                | Step::SetModuleOnline { .. }
                | Step::SetAssemblyPower { .. }
                | Step::SetAssemblyModuleOnline { .. } => ResourceSlot::ShipSystem,
                Step::Cast { .. } | Step::LaidCast { .. } | Step::StaticCast { .. } => ResourceSlot::CastSlot,
                _ => ResourceSlot::HullMotion,
            };
            let op = match step.as_ref() {
                Step::Install { .. }
                | Step::InstallExterior { .. }
                | Step::Uninstall { .. }
                | Step::LootNearby { .. }
                | Step::TakeNearby { .. }
                | Step::Call { .. } => Some(format!("step:{}", step.kind())),
                _ => None,
            };
            let ended_early = next.as_ref().is_some_and(|next| next.ended_early.is_some());
            let (step, reason) = match step.way_home().filter(|_| ended_early) {
                Some(home) => (Box::new(home), "bring the ship home from a round that ended early".into()),
                None => (step.clone(), format!("execute delegated step {}", step.kind())),
            };
            GoalTick::Propose(vec![CommandProposal {
                priority,
                goal_id: goal_id.to_owned(),
                resource,
                command: ShipCommand::ExecuteStep {
                    step,
                    parked_ok: *parked_ok,
                    known_wrecks: next.as_ref().map(|next| next.known.clone()).unwrap_or_default(),
                },
                reason,
                non_idempotent_op: op,
            }])
        }
        GoalKind::Sequence { steps, cursor } => {
            while *cursor < steps.len() {
                match tick_goal_kind(
                    goal_id,
                    priority,
                    &mut steps[*cursor],
                    world,
                    delivered,
                    options,
                ) {
                    GoalTick::Done => {
                        *cursor += 1;
                    }
                    other => return other,
                }
            }
            GoalTick::Done
        }
    }
}

fn should_use_leap(world: &ArbiterWorld, dist_m: f64) -> bool {
    if dist_m < MULTIHOP_LEAP_MIN_M
        || !world.ws.ship_params.has_online_leap
        || world.fitted_leap_id.is_none()
    {
        return false;
    }
    let sunlit = !world.snap.is_shaded(ghost_world::SHADOW_TEMP_K);
    let resume_mj = crate::exec::nav::leap_resume_cap_mj(
        dist_m,
        world.ws.ship_params.leap_speed_mps,
        world.ws.cap_max_mj,
        sunlit,
    );
    world.ws.cap_mj + 0.5 >= resume_mj
}

/// Non-blocking P0 Safety Shield mode machine (re-evaluated every tick against live `WorldState`).
#[derive(Debug, Default, Clone)]
pub struct EscapeMode {
    pub active: bool,
    pub recoverable: bool,
    pub last_contact: Option<String>,
    pub salve_used_ms: u64,
    pub psyche_used_ms: u64,
    /// Backoff timestamp after an `EscapeCast` failure (e.g. cast cooldown or >800 K heat) so the
    /// next tick falls back immediately to a Leap escape instead of stalling.
    pub cast_backoff_until_ms: u64,
    /// Whether fight-back has stopped counting on its aimed gun until the escape ends: the gun was unpowered or
    /// out of slugs, or the capacitor short of a shot and a Leap away.
    pub gun_out: bool,
    /// Debounces redundant `fly_to` calls to the same escape point while the ship is already
    /// accelerating away so EVE Frontier guidance does not reset thrust to 4-11 m/s.
    pub last_escape_fly: Option<(Vec3, u64)>,
    /// Whether this escape is, or was at any time, from players who did nothing.
    pub stepped_aside: bool,
    /// Whether it is, or was, from anyone, and not from heat or Strain alone.
    pub from_someone: bool,
    /// Whether a Leap has taken the ship away since it was last attacked.
    pub has_fled: bool,
    /// Whether it did, and to where the ship is safe but for the damage it has taken, with no shade to go to.
    pub rests_here: bool,
    /// Whether a goal waits for the end of the escape to fly on from wherever the ship is then.
    pub goal_flies_on: bool,
}

impl EscapeMode {
    /// Records an `EscapeCast` failure so subsequent ticks fall back to Leap escape for 15 s.
    pub fn note_cast_failed(&mut self, now_ms: u64) {
        self.cast_backoff_until_ms = now_ms.saturating_add(15_000);
    }

    /// Lets the next look give its orders again, because the last ones were not carried out.
    fn forget_orders(&mut self) {
        (self.last_escape_fly, self.salve_used_ms, self.psyche_used_ms) = (None, 0, 0);
    }
}

/// Whether the safety chain, an attack or the heat calls for an escape.
fn escape_needed(world: &ArbiterWorld, base_hull: f64, limits: &SafetyLimits) -> bool {
    matches!(world.chain_state, ChainState::Open { .. })
        || !world.snap.aggressors.is_empty()
        || world.snap.hull_damage > base_hull + 0.5
        || (!world.snap.is_shaded(limits.sunlit_k)
            && world.snap.internal_k >= world.snap.overheat_at_k - limits.overheat_margin_k)
}

/// Whether the best the ship can do from here is to fly into shade where nobody was met lately.
fn leads_to_shade(chain: &ChainState) -> bool {
    let ChainState::Closed { best_backup, .. } = chain else {
        return false;
    };
    matches!(best_backup.primitive, BackupPrimitive::Shade { in_kill_zone: false, .. })
}

/// Whether a ship that has fled may rest here: nothing tells of a danger but the damage that it has taken
/// elsewhere, and it knows of no shade to go to.
fn is_safe_but_hurt(ws: &WorldState, envelope: &RiskEnvelope, cal: &SafetyCalibration) -> bool {
    let mut unhurt = ws.clone();
    unhurt.threats.hull_damage_rose = false;
    let here = chain(&unhurt, envelope, cal);
    here.is_closed() && !leads_to_shade(&here)
}

/// Result of one tick of `EscapeMode`.
#[derive(Debug, Clone)]
pub enum EscapeTick {
    /// Safety chain is closed and no escape is active; goals may run normally.
    Nominal,
    /// Safety shield is active: emit these P0 proposals and block listed resource slots.
    Active {
        proposals: Vec<CommandProposal>,
        blocked_slots: HashSet<ResourceSlot>,
        contact_label: String,
        reason: String,
    },
    /// Escape just finished (chain closed + cooled in shade); resume or drop foreground goals.
    Resolved {
        drop_foreground: bool,
        /// Whether the ship got away from players who did nothing, among whom a goal may lead it again.
        stepped_aside: bool,
        contact_label: String,
    },
}

impl EscapeMode {
    /// Evaluates `world.chain_state` on every tick. Because this is non-blocking, a new threat
    /// arriving while cooling from heat immediately re-plans and downgrades `recoverable = false`.
    ///
    /// Player threat/evade decisions are owned by `ghost_world::safety_filter::chain` plus
    /// `ContactTracker` (which sets `ws.threats.known_hostile_evade` on hunters, closing
    /// opportunists, or aggressive pilots), so passive parked neutral/harmless players within
    /// 25 km do not cause unintended escape leaps when the safety chain is `Closed`.
    pub fn tick(
        &mut self,
        world: &ArbiterWorld,
        base_hull: f64,
        options: &RunOptions,
    ) -> EscapeTick {
        let is_needed = escape_needed(world, base_hull, &options.limits);
        // Getting away from players who did nothing needs no shade when a goal flies on.
        let ends_anywhere = self.stepped_aside && self.recoverable && self.goal_flies_on;
        let goes_on = self.active && !ends_anywhere && !world.is_held_still();
        if is_needed || (goes_on && leads_to_shade(&world.chain_state)) {
            let (contact_label, reason, plan, drops_mission) = match &world.chain_state {
                ChainState::Open {
                    contact,
                    plan,
                    reason,
                } => (
                    format!("{contact:?}"),
                    reason.clone(),
                    plan.clone(),
                    contact.drops_mission(),
                ),
                ChainState::Closed { best_backup, .. } if is_needed => (
                    "Inflight".into(),
                    "in-flight safety limit triggered".into(),
                    Some(best_backup.clone()),
                    true,
                ),
                ChainState::Closed { best_backup, .. } => (
                    self.last_contact.clone().unwrap_or_default(),
                    "safe but for the sun".into(),
                    Some(best_backup.clone()),
                    false,
                ),
            };
            // Players who do nothing only interrupt a goal.
            let is_attacked = !world.snap.aggressors.is_empty()
                || world.ws.threats.under_active_fire
                || world.ws.threats.targeting_me
                || world.snap.hull_damage > base_hull + 0.5;
            let steps_aside = world.ws.threats.leap_first && !is_attacked;
            self.stepped_aside |= steps_aside;
            self.from_someone |= steps_aside || is_attacked;
            let is_recov = options.auto_resume && (!drops_mission || steps_aside);
            if !self.active {
                self.active = true;
                self.recoverable = is_recov;
            } else if !is_recov {
                // Escalation during an ongoing recoverable cooldown immediately drops foreground.
                self.recoverable = false;
            }
            self.last_contact = Some(contact_label.clone());

            let mut blocked = HashSet::new();
            blocked.insert(ResourceSlot::HullMotion);
            blocked.insert(ResourceSlot::MinerOrWeapon);
            blocked.insert(ResourceSlot::CastSlot);
            blocked.insert(ResourceSlot::CargoTransfer);

            if !options.auto_escape {
                return EscapeTick::Active {
                    proposals: vec![CommandProposal {
                        priority: 0,
                        goal_id: "P0:safety".into(),
                        resource: ResourceSlot::HullMotion,
                        command: ShipCommand::Stop,
                        reason: format!("stop-only safety abort: {reason}"),
                        non_idempotent_op: None,
                    }],
                    blocked_slots: blocked,
                    contact_label,
                    reason,
                };
            }

            let mut proposals = Vec::new();
            // 1. Restore ship power if disabled.
            if !world.ws.ship_powered {
                proposals.push(CommandProposal {
                    priority: 0,
                    goal_id: "P0:safety".into(),
                    resource: ResourceSlot::ShipSystem,
                    command: ShipCommand::SetShipPower { powered: true },
                    reason: "restore ship power before escape".into(),
                    non_idempotent_op: None,
                });
            }

            let backup: Option<BackupPlan> = plan.or_else(|| evaluate_backup_decision(&world.ws).1);
            let strain_contact = matches!(
                world.chain_state,
                ChainState::Open {
                    contact: ghost_world::safety_filter::SafetyContact::StrainAndCorruption,
                    ..
                }
            );
            let thermal_safe_for_duel =
                world.ws.internal_k < world.snap.overheat_at_k - 60.0 && !strain_contact;
            let certified_duel = if options.fight_back && thermal_safe_for_duel {
                world.active_duel_assessment.as_ref().and_then(|duel| {
                    let weapon_id = world.fitted_weapon_id.as_ref()?;
                    let target_ball_id = duel.attacker_ball_id.as_ref()?;
                    if duel.gate_pass && world.fitted_weapon_range_m > 0.0 {
                        Some((duel, target_ball_id.clone(), weapon_id.clone()))
                    } else {
                        None
                    }
                })
            } else {
                None
            };
            // A shot of an aimed gun takes 30 MJ, which has to leave enough for the Leap that gets the ship away. Once
            // the gun cannot fire, the ship gets away for good.
            let aimed = world.fitted_weapon_aimed;
            if aimed && certified_duel.is_some() && world.ws.cap_mj < SHOT_MIN_CAP_MJ {
                self.gun_out = true;
            }
            let certified_duel = certified_duel.filter(|_| !(aimed && self.gun_out));
            let want_cast = certified_duel.is_none()
                && world.now_ms >= self.cast_backoff_until_ms
                && should_cast_for_escape(
                    &world.ws,
                    backup.as_ref(),
                    world.has_cast_gear,
                    !world.snap.aggressors.is_empty(),
                );

            // 2. Cancel active docking or conflicting cast plot.
            if world.ws.docking_mode {
                proposals.push(CommandProposal {
                    priority: 0,
                    goal_id: "P0:safety".into(),
                    resource: ResourceSlot::HullMotion,
                    command: ShipCommand::CancelDocking,
                    reason: "cancel docking during safety escape".into(),
                    non_idempotent_op: None,
                });
            }
            if world.ws.cast_plotted && !want_cast {
                proposals.push(CommandProposal {
                    priority: 0,
                    goal_id: "P0:safety".into(),
                    resource: ResourceSlot::CastSlot,
                    command: ShipCommand::CastAbort,
                    reason: "abort conflicting cast plot".into(),
                    non_idempotent_op: None,
                });
            }

            // 3. Wrap thermal salve or psyche inoculation when requested (20 s cooldown).
            if let Some(ref b) = backup {
                if b.use_thermal_salve
                    && world.ws.thermal_salves > 0
                    && world.now_ms.saturating_sub(self.salve_used_ms) >= 20_000
                {
                    self.salve_used_ms = world.now_ms;
                    proposals.push(CommandProposal {
                        priority: 0,
                        goal_id: "P0:safety".into(),
                        resource: ResourceSlot::ShipSystem,
                        command: ShipCommand::UseConsumable {
                            type_name: "Thermal Salve".into(),
                        },
                        reason: "wrap Thermal Salve for safety escape".into(),
                        non_idempotent_op: None,
                    });
                } else if b.use_psyche_inoc
                    && world.ws.psyche_inoculations > 0
                    && world.now_ms.saturating_sub(self.psyche_used_ms) >= 20_000
                {
                    self.psyche_used_ms = world.now_ms;
                    proposals.push(CommandProposal {
                        priority: 0,
                        goal_id: "P0:safety".into(),
                        resource: ResourceSlot::ShipSystem,
                        command: ShipCommand::UseConsumable {
                            type_name: "Psyche Inoculation".into(),
                        },
                        reason: "wrap Psyche Inoculation for strain/corruption".into(),
                        non_idempotent_op: None,
                    });
                }
            }

            // 4. Emit the fight-back (opt-in, strictly gated) or escape actuator command.
            let leap_first_open_range =
                close_armed_attacker_needs_leap_first(&world.ws, !world.snap.aggressors.is_empty());
            if let Some((duel, target_ball_id, weapon_id)) = certified_duel {
                let fight_min_m = duel.recommended_fight_min_m.max(LASER_KILL_RANGE_M);
                let in_weapon_range = duel.range_m <= world.fitted_weapon_range_m
                    && duel
                        .recommended_fight_max_m
                        .is_none_or(|mx| duel.range_m <= mx);
                if duel.action == DuelAction::OpenRange || duel.range_m < fight_min_m {
                    // Never sit inside 12 km Cutting Laser kill range: Leap-open range first.
                    let here = world.snap.position.unwrap_or(world.ws.pos);
                    let away = open_range_escape_point(&world.ws, here);
                    let dist = norm(sub(away, here));
                    let use_leap =
                        world.fitted_leap_id.is_some() && world.ws.cap_mj >= ESCAPE_LEAP_MIN_CAP_MJ;
                    proposals.push(CommandProposal {
                        priority: 0,
                        goal_id: "P0:safety".into(),
                        resource: ResourceSlot::HullMotion,
                        command: ShipCommand::FlyToPoint {
                            point: away,
                            distance: 50.0,
                            go_around: !use_leap,
                            activate_leap: use_leap,
                            into_shade: false,
                        },
                        reason: format!(
                            "duel open_range past {:.0} m against {} (range={:.0} m, win_p10={:.2}, dist={:.0} m)",
                            fight_min_m, duel.attacker_name, duel.range_m, duel.posterior_win_p10, dist
                        ),
                        non_idempotent_op: None,
                    });
                } else if in_weapon_range {
                    self.last_escape_fly = None;
                    if world.ws.leaping && world.fitted_leap_id.is_some() {
                        proposals.push(CommandProposal {
                            priority: 0,
                            goal_id: "P0:safety".into(),
                            resource: ResourceSlot::HullMotion,
                            command: ShipCommand::DeactivateLeap,
                            reason: format!(
                                "deactivate Leap at {:.0} m to hold fire on {}",
                                duel.range_m, duel.attacker_name
                            ),
                            non_idempotent_op: None,
                        });
                    }
                    proposals.push(CommandProposal {
                        priority: 0,
                        goal_id: "P0:safety".into(),
                        resource: ResourceSlot::MinerOrWeapon,
                        command: ShipCommand::EngageTarget {
                            target_ball_id,
                            weapon_module_id: weapon_id,
                        },
                        reason: format!(
                            "duel fight_back against {} (range={:.0} m, win_p10={:.2}, lose_p90={:.2}, lens={})",
                            duel.attacker_name,
                            duel.range_m,
                            duel.posterior_win_p10,
                            duel.posterior_lose_p90,
                            duel.lens_update.best_lens.label()
                        ),
                        non_idempotent_op: None,
                    });
                } else {
                    self.last_escape_fly = None;
                    proposals.push(CommandProposal {
                        priority: 0,
                        goal_id: "P0:safety".into(),
                        resource: ResourceSlot::HullMotion,
                        command: ShipCommand::Stop,
                        reason: format!(
                            "duel hold outside weapon range ({:.0} m > {:.0} m)",
                            duel.range_m, world.fitted_weapon_range_m
                        ),
                        non_idempotent_op: None,
                    });
                }
            } else if want_cast {
                self.last_escape_fly = None;
                if world.ws.leaping && world.fitted_leap_id.is_some() {
                    proposals.push(CommandProposal {
                        priority: 0,
                        goal_id: "P0:safety".into(),
                        resource: ResourceSlot::HullMotion,
                        command: ShipCommand::DeactivateLeap,
                        reason: "deactivate Leap after clearing weapon range before escape cast"
                            .into(),
                        non_idempotent_op: None,
                    });
                }
                proposals.push(CommandProposal {
                    priority: 0,
                    goal_id: "P0:safety".into(),
                    resource: ResourceSlot::CastSlot,
                    command: ShipCommand::EscapeCast,
                    reason: format!("escape cast away ({contact_label})"),
                    non_idempotent_op: None,
                });
            } else if self.rests_here || stays_in_shade(&world.chain_state, &world.snap, &options.limits) {
                // Nothing to do until the fight counts as over, or the ship has cooled down.
            } else if backup.is_some() || leap_first_open_range {
                let here = world.snap.position.unwrap_or(world.ws.pos);
                let to_open_space = matches!(
                    backup.as_ref().map(|b| &b.primitive),
                    Some(BackupPrimitive::Shade { occluder_ball_id, .. }) if occluder_ball_id.starts_with("cold-space:")
                );
                let (dest, is_away_leg) = if leap_first_open_range {
                    // 0.8.3.1 high-tier Cutting Laser defense: open range past 12 km by Leap
                    // immediately instead of hiding behind a close rock or sitting stationary.
                    let away = match backup.as_ref().map(|b| &b.primitive) {
                        Some(BackupPrimitive::AwayThenShade { escape_point, .. })
                            if norm(sub(*escape_point, here)) >= 25_000.0 =>
                        {
                            *escape_point
                        }
                        _ => open_range_escape_point(&world.ws, here),
                    };
                    (Some(away), true)
                } else {
                    match backup.as_ref().map(|b| &b.primitive) {
                        Some(BackupPrimitive::Shade { point, .. }) => (Some(*point), false),
                        Some(BackupPrimitive::AwayThenShade {
                            escape_point,
                            shade_point,
                            ..
                        }) => {
                            // Fly away from attackers first while threats are close, then shade.
                            if norm(sub(*escape_point, here)) > 2_000.0
                                && (world.ws.threats.under_active_fire
                                    || world.ws.threats.attacking_me
                                    || !world.snap.aggressors.is_empty())
                            {
                                (Some(*escape_point), true)
                            } else {
                                (Some(*shade_point), false)
                            }
                        }
                        Some(BackupPrimitive::Hold) | None => (world.nearest_shade_point(), false),
                    }
                };
                let fallback_latched = self.last_escape_fly.and_then(|(pt, ts)| {
                    (world.now_ms.saturating_sub(ts) < 15_000 && norm(sub(pt, here)) > 150.0)
                        .then_some(pt)
                });
                if let Some(candidate_point) = dest.or(fallback_latched) {
                    // Latch the active escape destination for up to 15 s (until within 150 m) so
                    // oscillating backup candidates cannot flip the ship or spam fly_to during the
                    // final 1.5 km approach into shade. When latching a fresh `AwayThenShade` leg,
                    // vary its bearing/distance within the certified safe band so repeated escapes
                    // do not fly to a predictable point.
                    let (point, freshly_latched, since_issue_ms) = match self.last_escape_fly {
                        Some((latched_pt, ts))
                            if world.now_ms.saturating_sub(ts) < 15_000
                                && norm(sub(latched_pt, here)) > 150.0 =>
                        {
                            (latched_pt, false, world.now_ms.saturating_sub(ts))
                        }
                        Some((_, ts)) if world.now_ms.saturating_sub(ts) < 3_000 => {
                            // Even after arriving within 150 m, debounce re-issuing for 3 s so
                            // the ship can settle into shade instead of spamming fly_to at 1 Hz.
                            (candidate_point, false, world.now_ms.saturating_sub(ts))
                        }
                        _ => {
                            let chosen = if is_away_leg {
                                let varied = vary_away_escape_point(
                                    candidate_point,
                                    here,
                                    &world.ws,
                                    &recent_escape_points(),
                                    next_escape_seed(),
                                );
                                record_recent_escape_point(varied);
                                varied
                            } else {
                                candidate_point
                            };
                            self.last_escape_fly = Some((chosen, world.now_ms));
                            (chosen, true, 0)
                        }
                    };
                    let dist = norm(sub(point, here));
                    // Under P0 emergency escape, engage Leap whenever fitted and cap >= 40 MJ
                    // (or normal should_use_leap), never sublight crawling 50-250 km under fire.
                    let emergency_leap = dist >= BACKUP_LEAP_MIN_DISTANCE_M
                        && world.fitted_leap_id.is_some()
                        && (should_use_leap(world, dist)
                            || world.ws.cap_mj >= ESCAPE_LEAP_MIN_CAP_MJ);
                    // Wait 5 s for Leap spool-up (0 -> >500 m/s) before re-issuing fly_to +
                    // activate_module so we never spam fly_to every tick while accelerating.
                    let need_reissue = freshly_latched
                        || (emergency_leap && !world.ws.leaping && since_issue_ms >= 5_000)
                        || (!world.ws.leaping && world.snap.speed < 15.0 && since_issue_ms >= 3_000);
                    if need_reissue {
                        self.last_escape_fly = Some((point, world.now_ms));
                        proposals.push(CommandProposal {
                            priority: 0,
                            goal_id: "P0:safety".into(),
                            resource: ResourceSlot::HullMotion,
                            command: ShipCommand::FlyToPoint {
                                point,
                                distance: if is_away_leg { 50.0 } else { SHADE_GAP_M },
                                go_around: !emergency_leap,
                                activate_leap: emergency_leap,
                                into_shade: !is_away_leg && !to_open_space,
                            },
                            reason: format!(
                                "escape toward shade ({:.0} m, leap={emergency_leap}, {contact_label})",
                                dist
                            ),
                            non_idempotent_op: None,
                        });
                    }
                } else {
                    self.last_escape_fly = None;
                    proposals.push(CommandProposal {
                        priority: 0,
                        goal_id: "P0:safety".into(),
                        resource: ResourceSlot::HullMotion,
                        command: ShipCommand::Stop,
                        reason: format!("hold safe stop ({contact_label})"),
                        non_idempotent_op: None,
                    });
                }
            }

            return EscapeTick::Active {
                proposals,
                blocked_slots: blocked,
                contact_label,
                reason,
            };
        }

        // Chain is closed: if we were escaping, wait until the ship has cooled before resolving.
        if self.active {
            let mut blocked = HashSet::new();
            blocked.insert(ResourceSlot::HullMotion);
            blocked.insert(ResourceSlot::MinerOrWeapon);
            blocked.insert(ResourceSlot::CastSlot);
            // Whether a way into shade leads past those it left shows only from where its Leap has brought it.
            if world.ws.leaping && !ends_anywhere {
                return EscapeTick::Active {
                    proposals: Vec::new(),
                    blocked_slots: blocked,
                    contact_label: "Cooldown".into(),
                    reason: "waiting for the end of the Leap".into(),
                };
            }
            let cool = world.snap.internal_k <= world.snap.overheat_at_k - 50.0;
            if cool {
                self.active = false;
                self.last_escape_fly = None;
                self.has_fled = false;
                self.from_someone = false;
                self.gun_out = false;
                let drop_fg = !self.recoverable;
                self.recoverable = false;
                let contact_label = self
                    .last_contact
                    .take()
                    .unwrap_or_else(|| "Safety".into());
                return EscapeTick::Resolved {
                    drop_foreground: drop_fg,
                    stepped_aside: std::mem::take(&mut self.stepped_aside),
                    contact_label,
                };
            }
            return EscapeTick::Active {
                proposals: vec![CommandProposal {
                    priority: 0,
                    goal_id: "P0:safety".into(),
                    resource: ResourceSlot::HullMotion,
                    command: ShipCommand::Stop,
                    reason: format!(
                        "cooling in shade ({:.0} K / {:.0} K)",
                        world.snap.internal_k, world.snap.overheat_at_k
                    ),
                    non_idempotent_op: None,
                }],
                blocked_slots: blocked,
                contact_label: "Cooldown".into(),
                reason: "waiting for thermal cooldown in shade".into(),
            };
        }

        EscapeTick::Nominal
    }
}

/// Deterministic per-tick resource arbiter: sorts proposals by `(priority, goal_id)` and accepts at
/// most ONE command per `ResourceSlot`, rejecting any slot blocked by P0 safety.
pub fn arbitrate(
    mut proposals: Vec<CommandProposal>,
    blocked_slots: &HashSet<ResourceSlot>,
) -> Vec<CommandProposal> {
    proposals.sort_by(|a, b| a.priority.cmp(&b.priority).then_with(|| a.goal_id.cmp(&b.goal_id)));
    let mut claimed: HashSet<ResourceSlot> = HashSet::new();
    let mut winners = Vec::new();
    for p in proposals {
        // P0 Safety proposals may claim slots that are blocked for lower priorities.
        if p.priority > 0 && blocked_slots.contains(&p.resource) {
            continue;
        }
        if claimed.insert(p.resource.clone()) {
            winners.push(p);
        }
    }
    winners
}

/// Durable intent record written around non-idempotent RPCs (`start_job`, `deposit`, `transfer`)
/// so a crash or restart never blindly submits a duplicate side effect.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingIntent {
    pub goal_id: String,
    pub op: String,
    pub started_ms: u64,
}

/// Level-triggered durable daemon state (`daemon_state.json`).
/// Persists ONLY what cannot be observed from live space: active goals, completed mission keys,
/// delivered counts, active printer bindings, and any in-flight non-idempotent intent.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArbiterState {
    pub version: u32,
    pub goals: Vec<ActiveGoal>,
    #[serde(default)]
    pub completed_missions: BTreeSet<String>,
    #[serde(default)]
    pub delivered: BTreeMap<String, u64>,
    #[serde(default)]
    pub active_jobs: BTreeMap<String, u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pending_intent: Option<PendingIntent>,
    /// Most recently used escape coordinates (persisted across restarts/swaps so cold-space and
    /// `AwayThenShade` escapes do not repeat predictable destinations).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub recent_escape_points: Vec<Vec3>,
    pub updated_ms: u64,
}

impl Default for ArbiterState {
    fn default() -> Self {
        Self {
            version: 1,
            goals: Vec::new(),
            completed_missions: BTreeSet::new(),
            delivered: BTreeMap::new(),
            active_jobs: BTreeMap::new(),
            pending_intent: None,
            recent_escape_points: Vec::new(),
            updated_ms: now_ms(),
        }
    }
}

impl ArbiterState {
    pub fn load(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("reading arbiter state {}", path.display()))?;
        let parsing = || format!("parsing arbiter state {}", path.display());
        let mut state: Value = serde_json::from_str(&raw).with_context(parsing)?;
        // A goal that this version cannot read goes alone, so that the missions that are done stay known.
        if let Some(goals) = state.get_mut("goals").and_then(Value::as_array_mut) {
            goals.retain(|goal| ActiveGoal::deserialize(goal).is_ok());
        }
        serde_json::from_value(state).with_context(parsing)
    }

    pub fn save(&mut self, path: &Path) -> Result<()> {
        self.updated_ms = now_ms();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_string_pretty(self)?)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }
}

/// Lifts a mission's typed `Step` list into a level-triggered `ActiveGoal` for the arbiter.
pub fn mission_to_active_goal(
    mission_id: &str,
    priority: u8,
    mission_sha: &str,
    steps: &[crate::step::MissionStep],
) -> Option<ActiveGoal> {
    let mut lifted = Vec::new();
    let mut all_background = !steps.is_empty();

    for ms in steps {
        let step_parked_ok = ms.risk.parked_ok.map(|n| n as usize);
        if step_parked_ok.is_some() {
            all_background = false;
            lifted.push(GoalKind::DelegatedStep {
                step: Box::new(ms.step.clone()),
                completed: false,
                parked_ok: step_parked_ok,
                next: None,
            });
            continue;
        }
        match &ms.step {
            Step::Shade { .. } => {
                all_background = false;
                lifted.push(GoalKind::SeekShade {
                    max_external_k: CRAFT_VERIFIED_SHADE_K,
                });
            }
            Step::Travel { point: Some(pt), gap, .. } => {
                all_background = false;
                lifted.push(GoalKind::FlyToPoint { point: *pt, gap_m: gap.unwrap_or(50.0) });
            }
            Step::Wait { seconds } => {
                lifted.push(GoalKind::WaitUntil {
                    duration_ms: (*seconds * 1000.0).max(0.0) as u64,
                    until_ms: None,
                });
            }
            Step::Recharge { to } => {
                lifted.push(GoalKind::RechargeCap { target_mj: *to });
            }
            Step::Craft {
                module,
                module_id,
                recipe_id,
                runs,
                keep,
                fit,
            } => {
                let machine_key = match (module, module_id) {
                    (Some(ModuleTarget::ByName(n)), _) => format!("type:{}", n.to_ascii_lowercase()),
                    (Some(ModuleTarget::ByType(t)), _) => {
                        format!("type:{}", t.type_name.to_ascii_lowercase())
                    }
                    (Some(ModuleTarget::ById(id)), _) | (None, Some(id)) => format!("id:{id}"),
                    (None, None) => "type:printer".into(),
                };
                let run_count = runs.unwrap_or(1).clamp(1, u32::MAX as u64) as u32;
                lifted.push(GoalKind::CraftOrder {
                    machine_key,
                    recipe_id: *recipe_id,
                    runs: run_count,
                    keep: keep.clone(),
                    target_batches: 1,
                    completed_batches: 0,
                    batch_started: false,
                    fit: *fit,
                });
            }
            Step::Undock {} => {
                all_background = false;
                lifted.push(GoalKind::Undock);
            }
            Step::Refuel {
                amount,
                fuel_type,
                floor_kg,
                to_kg,
            } => {
                lifted.push(GoalKind::Refuel {
                    target_kg: to_kg.or(*floor_kg).unwrap_or(500.0),
                    explicit_to_kg: *to_kg,
                    amount: *amount,
                    fuel_type: fuel_type.clone(),
                    completed: false,
                });
            }
            Step::FinishOrders { .. } => {
                lifted.push(GoalKind::FinishOrders);
            }
            Step::Use { item_type } => {
                lifted.push(GoalKind::UseItem {
                    item_type: item_type.clone(),
                    completed: false,
                });
            }
            Step::Jump { target, gate_to } => {
                all_background = false;
                let bid = match target {
                    Some(Target::ByBallId(b)) => Some(b.clone()),
                    _ => None,
                };
                lifted.push(GoalKind::JumpGate {
                    target_ball_id: bid,
                    gate_to: gate_to.clone(),
                    origin_system_id: None,
                });
            }
            // Route `Step::Harvest`, `Step::Cast` (all variants), and remaining steps through
            // `GoalKind::DelegatedStep` so they reuse the full live executors (`exec/harvest.rs`,
            // `runner.rs::execute_cast` with quote/distance/alignment/re-certification, etc.).
            other => {
                all_background = false;
                lifted.push(GoalKind::DelegatedStep {
                    step: Box::new(other.clone()),
                    completed: false,
                    parked_ok: step_parked_ok,
                    next: None,
                });
            }
        }
    }

    if lifted.is_empty() {
        return None;
    }
    let goal = if lifted.len() == 1 {
        lifted.remove(0)
    } else {
        GoalKind::Sequence {
            steps: lifted,
            cursor: 0,
        }
    };
    Some(ActiveGoal {
        id: mission_id.to_owned(),
        priority,
        mission_sha256: Some(mission_sha.to_owned()),
        background: all_background,
        goal,
    })
}

/// Stops the client from drawing the game world, which it does again each time it starts. The log has a refusal, and
/// the ship can be flown either way.
async fn stop_drawing(client: &mut impl GhostClient) {
    if client.call("get_render_off", json!({})).await.is_ok_and(|reply| reply["render_off"] == false) {
        let _ = client.call("set_render_off", json!({"on": true})).await;
    }
}

/// Stops the ship, unless the flight is another program's: the daemon keeps the lease for as long as its own lasts.
async fn stop_own_flight(client: &mut impl GhostClient) {
    if client.holds_lease() {
        let _ = client.call("stop", json!({})).await;
    }
}

/// Lets a moment pass in which the ship is between two systems and can do nothing.
async fn wait_for_system(config: &DaemonConfig, status: &mut DaemonStatus, signals: &EventSignals) {
    status.last_event = Some("system_loading_wait".into());
    write_daemon_status(&config.status_file, status);
    signals.wait_or_timeout(SOON.min(config.tick_interval)).await;
}

/// Runs the single-owner tick-driven arbiter daemon session over an authenticated `GhostClient`.
///
/// Replaces blocking inline stack execution with one owner loop:
/// - Wakes immediately on Pipe 1 events via `EventSignals::wait_or_timeout` (<= 500 ms backstop).
/// - Beats the F Prime `LeaseHeartbeat` whenever it runs, in whatever step, and honors
///   `take_reclaimed()` fencing.
/// - Holds the writer lease only while something is under way, so that other programs can act on the
///   ship the rest of the time, and claims it when it has to act. Ends with an error once the lease is
///   lost in between.
/// - Evaluates P0 Safety Shield (`EscapeMode`), P1 Manual Stop, and P2..PN Goals on every tick.
/// - Arbitrates shared resources (`HullMotion`, `MinerOrWeapon`, `CastSlot`, `Printer(key)`) so
///   background crafts run concurrently with foreground flight while higher priorities win conflicts.
/// - Persists level-triggered `ArbiterState` (`daemon_state.json`) across restarts and binary swaps.
///
/// While a step has the ship and `client`, orders to printers and refineries go out on connections that `connect`
/// opens. Where it fails they wait for the end of the step.
#[allow(clippy::too_many_arguments)]
pub async fn run_arbiter_daemon_session<C: GhostClient>(
    client: &mut impl GhostClient,
    connect: &impl AsyncFn() -> Result<C>,
    config: &DaemonConfig,
    overlay: &LocalOverlay,
    base_options: &RunOptions,
    reconnects: u64,
    signals: Arc<EventSignals>,
    heartbeat: Arc<LeaseHeartbeat>,
) -> Result<DaemonReport> {
    let mut owner = Box::pin(run_arbiter_daemon_session_inner(
        client,
        connect,
        config,
        overlay,
        base_options,
        reconnects,
        signals,
        Arc::clone(&heartbeat),
    ));
    // The loop runs when an answer of the game, an event or the end of a wait wakes it. So no step looks
    // dead for being long, and a call that is never answered does.
    std::future::poll_fn(|cx| {
        heartbeat.beat();
        owner.as_mut().poll(cx)
    })
    .await
}

#[allow(clippy::too_many_arguments)]
async fn run_arbiter_daemon_session_inner<C: GhostClient>(
    client: &mut impl GhostClient,
    connect: &impl AsyncFn() -> Result<C>,
    config: &DaemonConfig,
    overlay: &LocalOverlay,
    base_options: &RunOptions,
    reconnects: u64,
    signals: Arc<EventSignals>,
    heartbeat: Arc<LeaseHeartbeat>,
) -> Result<DaemonReport> {
    let state_path = config.status_file.with_file_name("daemon_state.json");
    let mut state = ArbiterState::load(&state_path).unwrap_or_default();
    seed_recent_escape_points(&state.recent_escape_points);
    let mut poll_cache = StaggeredPollCache::new();
    let mut contacts = ContactTracker::default();
    let mut escape = EscapeMode::default();
    let mut cast_plotted = false;
    let mut atlas = config
        .atlas_path
        .as_deref()
        .and_then(|p| Atlas::load(p).ok())
        .unwrap_or_default();
    let mut live_overlay = overlay.clone();
    let mut last_overlay = config.overlay_path.as_deref().and_then(overlay_written);
    let mut self_char_id = base_options.limits.self_character_id;
    let mut character_sheet_tracker = CharacterSheetTracker::default();
    let mut last_character_sheet_at: Option<Instant> = None;
    if self_char_id.is_none()
        && let Ok(sheet) = client.call("get_character_sheet", json!({})).await
    {
        self_char_id = sheet["character_id"]
            .as_u64()
            .or_else(|| sheet["character_id"].as_str().and_then(|s| s.parse().ok()));
        last_character_sheet_at = Some(Instant::now());
        if let Some(ref sink) = base_options.log {
            for ev in character_sheet_tracker.observe(&sheet) {
                sink.write("decision", "skills_event", ev);
            }
        }
    }
    let mut limits = live_overlay.tighten_limits(SafetyLimits {
        self_character_id: self_char_id,
        parked_ok: true,
        ..SafetyLimits::default()
    });
    let env = RiskEnvelope::default();
    let cal = SafetyCalibration::default();

    let mut exec_options = base_options.clone();
    take_overlay(&mut exec_options, &live_overlay, &limits);
    exec_options.external_lease_renewer = true;
    exec_options.heartbeat = Some(Arc::clone(&heartbeat));
    exec_options.stack_file = Some(config.stack_file.clone());
    if exec_options.control_file.is_none() {
        exec_options.control_file = Some(config.control_file.clone());
    }
    if exec_options.signals.is_none() {
        exec_options.signals = Some(Arc::clone(&signals));
    }

    // The goals that had an order refused beside the last step.
    let mut refused_beside: HashSet<String> = HashSet::new();
    let mut ticks = 0u64;
    let mut stops_drawing = config.render_off;
    let mut guard_escapes = 0u64;
    let started = Instant::now();
    let mut baseline_hull: Option<f64> = None;
    let mut fight = Fight::default();
    let mut stack = StackWatch { path: config.stack_file.clone(), ..StackWatch::default() };
    let mut last_industry_tick = 0u64;
    let mut overview_tick = 0u64;
    let mut current_mode: &'static str = "Rest";
    let mut park_announced = false;
    let mut seek_shade_after_failure: Option<String> = None;
    let mut heat_guard_reported = false;
    let mut fuel_low_reported = false;
    let mut last_auto_refuel_tick = 0u64;
    let mut last_auto_print_tick = 0u64;
    let mut last_fuel_headroom_at: Option<Instant> = None;
    let mut last_below_bingo: Option<bool> = None;
    let mut auto_fuel_printer_job: Option<(String, u64)> = None;
    let mut goal_failures: HashMap<String, GoalFailure> = HashMap::new();
    let mut industry_slots: HashMap<String, IndustrySlot> = HashMap::new();
    let mut cargo_counts: HashMap<String, u64> = HashMap::new();
    let mut fitted_leap_id: Option<Value> = None;
    let mut leap_leg: Option<LeapUnderWay> = None;
    // Where the last guided flight goes, and whether it goes around things.
    let mut ordered_flight: Option<(Vec3, bool)> = None;
    // Whether the ship was flown under the lease held now. The game ends such a flight with the lease.
    let mut flown = false;
    let mut fitted_miner_id: Option<Value> = None;
    let mut fitted_weapon_id: Option<Value> = None;
    let mut fitted_weapon_range_m: f64 = 0.0;
    let mut fitted_weapon_aimed = false;
    let mut duel_policy: Option<Arc<DuelPolicy>> = base_options.duel_policy.clone();
    let mut duel_policy_path: Option<std::path::PathBuf> = config
        .duel_policy_path
        .clone()
        .or_else(|| live_overlay.duel_policy_path.as_deref().map(std::path::PathBuf::from));
    let mut last_duel_policy_mtime: Option<std::time::SystemTime> = None;
    if duel_policy.is_none()
        && let Some(ref dp_path) = duel_policy_path
        && dp_path.exists()
        && let Ok(loaded) = DuelPolicy::load(dp_path)
    {
        last_duel_policy_mtime = std::fs::metadata(dp_path).and_then(|m| m.modified()).ok();
        duel_policy = Some(Arc::new(loaded));
    }
    let mut lens_tracker = InFightLensTracker::default();
    let mut last_duel_gate_key: Option<String> = None;
    let mut prev_ship_powered = true;
    let mut prev_solar_system_id: Option<u64> = None;
    let mut prev_ship_pos: Option<Vec3> = None;
    let mut prev_hull_damage: Option<(f64, Instant)> = None;
    let mut last_chain_key: Option<String> = None;
    let mut recent_escape_occluders: Vec<(String, Instant)> = Vec::new();
    let mut recent_contacts: Vec<(Vec3, Instant)> = Vec::new();
    let mut active_escape_occluder: Option<String> = None;

    if let Some(ref sink) = base_options.log {
        sink.write(
            "meta",
            "start",
            json!({
                "mode": "arbiter",
                "version": crate::BUILD_VERSION,
                "git_sha": crate::GIT_SHA,
                "pid": std::process::id(),
                "read_only": false,
                "character_id": self_char_id,
            }),
        );
        sink.write("decision", "mode", json!({"from": "Init", "to": current_mode}));
    }

    // Optional startup hull rename from LocalOverlay (zero private names in gmind).
    if let Some(ref wanted_name) = overlay.preferred_ship_name
        && !wanted_name.trim().is_empty()
        && let Ok(st) = client.call("get_ship_state", json!({})).await
        && st["ship_name"].as_str() != Some(wanted_name.as_str())
    {
        let _ = client
            .call("rename_ship", json!({"name": wanted_name}))
            .await;
    }

    let mut status =
        DaemonStatus::for_current_process("arbiter", reconnects, Some("started".into()));
    write_daemon_status(&config.status_file, &status);

    loop {
        let tick_started = Instant::now();

        // P1: Manual stop is checked on EVERY tick before any craft or flight action.
        if let Some(reason) = stop_requested(&config.control_file) {
            stop_own_flight(client).await;
            clear_control_file(&config.control_file);
            let _ = state.save(&state_path);
            status.state = "stopped".into();
            status.updated_ms = now_ms();
            status.last_event = Some(format!("stop: {reason}"));
            write_daemon_status(&config.status_file, &status);
            dispatch_hooks(&config.hooks, "stop", &json!({"reason": reason}));
            return Ok(DaemonReport {
                ticks,
                guard_escapes,
                stack_runs: status.stack_runs,
                stopped_cleanly: true,
                stop_reason: Some(reason),
            });
        }

        if config.max_ticks > 0 && ticks >= config.max_ticks {
            let _ = state.save(&state_path);
            status.state = "idle_done".into();
            status.updated_ms = now_ms();
            write_daemon_status(&config.status_file, &status);
            return Ok(DaemonReport {
                ticks,
                guard_escapes,
                stack_runs: status.stack_runs,
                stopped_cleanly: true,
                stop_reason: None,
            });
        }

        ticks += 1;
        // Hot-reload local overlay.toml on mtime change (e.g. 5-minute on-chain intel refresh).
        if let Some(ref ov_path) = config.overlay_path
            && let written @ Some(_) = overlay_written(ov_path)
            && last_overlay != written
        {
            last_overlay = written;
            let reloaded = load_overlay_from(ov_path);
            if let (Err(error), Some(sink)) = (&reloaded, &base_options.log) {
                sink.write("decision", "overlay_refused", json!({"error": format!("{error:#}")}));
            }
            if let Ok(reloaded) = reloaded {
                if let Some(ref sink) = base_options.log {
                    sink.write(
                        "decision",
                        "overlay_reloaded",
                        json!({
                            "avoid_zones": reloaded.avoid_zones.len(),
                            "avoid_pilots": reloaded.avoid_pilots.len(),
                            "pilot_profiles": reloaded.pilot_profiles.len(),
                            "known_weapons": reloaded.arms.known_pilots(),
                            "creches": reloaded.creches.keys().collect::<Vec<_>>(),
                        }),
                    );
                }
                live_overlay = reloaded;
                if config.duel_policy_path.is_none() {
                    duel_policy_path = live_overlay
                        .duel_policy_path
                        .as_deref()
                        .map(std::path::PathBuf::from);
                }
                limits = live_overlay.tighten_limits(SafetyLimits {
                    self_character_id: self_char_id,
                    parked_ok: true,
                    ..SafetyLimits::default()
                });
                take_overlay(&mut exec_options, &live_overlay, &limits);
            }
        }
        if let Some(ref dp_path) = duel_policy_path
            && let Ok(mtime) = std::fs::metadata(dp_path).and_then(|m| m.modified())
            && last_duel_policy_mtime != Some(mtime)
        {
            last_duel_policy_mtime = Some(mtime);
            if let Ok(reloaded) = DuelPolicy::load(dp_path) {
                if let Some(ref sink) = base_options.log {
                    sink.write(
                        "decision",
                        "duel_policy_reloaded",
                        json!({
                            "schema": reloaded.schema,
                            "valid_until_utc": reloaded.valid_until_utc,
                            "pilots": reloaded.pilots.len(),
                            "min_p10_win": reloaded.gate.min_p10_win,
                            "max_p90_lose": reloaded.gate.max_p90_lose,
                        }),
                    );
                }
                duel_policy = Some(Arc::new(reloaded));
            }
        }
        if signals.take_object_changed() {
            poll_cache.notify_object_event();
        }
        if signals.take_dock_changed() {
            poll_cache.invalidate_modules();
            fitted_leap_id = None;
            fitted_miner_id = None;
            fitted_weapon_id = None;
            fitted_weapon_range_m = 0.0;
        }
        let industry_wakeup = signals.take_industry_job_ready();

        // Engage or release the Leap under way first, because at 7 km/s a late release overshoots.
        if let Some(leap) = leap_leg.take() {
            leap_leg = leap.look(client, base_options).await;
        }

        // 1. OBSERVE: one batched 1 Hz telemetry RPC + cached static occluders + 3D player coords.
        limits.indoors = is_indoors(&state.goals, prev_solar_system_id.unwrap_or(0));
        let (mut snap, extras) = match read_live_tick_batch(client, &limits, &mut poll_cache).await {
            Err(err) if is_system_loading(&err) => {
                wait_for_system(config, &mut status, &signals).await;
                continue;
            }
            read => read?,
        };
        // Nothing read from one ship holds for another.
        if extras.new_ship {
            (baseline_hull, fight, prev_hull_damage) = (None, Fight::default(), None);
            (prev_solar_system_id, prev_ship_pos, leap_leg) = (None, None, None);
            (fitted_leap_id, fitted_miner_id, fitted_weapon_id) = (None, None, None);
            fitted_weapon_range_m = 0.0;
            (last_industry_tick, last_auto_refuel_tick, last_auto_print_tick) = (0, 0, 0);
            (last_fuel_headroom_at, last_below_bingo, fuel_low_reported) = (None, None, false);
            auto_fuel_printer_job = None;
            industry_slots.clear();
            cargo_counts.clear();
        }
        status.ticks = ticks;
        status.updated_ms = now_ms();
        status.solar_system_id = Some(snap.solar_system_id);
        status.external_k = Some(snap.external_k);

        let gate_jumps = signals.take_gate_jumps();
        let prev_sys_before_tick = prev_solar_system_id;
        if snap.solar_system_id != 0 {
            prev_solar_system_id = Some(snap.solar_system_id);
        }
        for jump in &gate_jumps {
            atlas.record_gate_link(jump.from, None, jump.to, jump.to_name.as_deref(), now_ms());
        }
        if let Some(ref path) = config.atlas_path
            && !gate_jumps.is_empty()
        {
            let _ = atlas.save(path);
        }
        if !escape.active
            && let Some(jump) = gate_jumps.last()
            && let Some(ref sink) = base_options.log
        {
            let map_info = client
                .call("get_map_info", json!({"system": ""}))
                .await
                .ok();
            let (dest_name, dest_security, dest_status) = map_info
                .as_ref()
                .map(extract_system_security)
                .unwrap_or((None, None, None));
            sink.write(
                "decision",
                "gate_jump",
                json!({
                    "source": "passive",
                    "origin_system_id": jump.from,
                    "dest_system_id": jump.to,
                    "dest_system_name": dest_name,
                    "dest_security": dest_security,
                    "dest_status": dest_status,
                }),
            );
        }

        if let Some(landed_in) = signals.take_cast_arrived()
            && let Some(ref sink) = base_options.log
        {
            let from = (prev_sys_before_tick, prev_ship_pos);
            let now = (snap.solar_system_id, snap.position);
            sink.write("decision", "cast_completed", passive_cast(from, landed_in, now));
        }
        if let Some(p) = snap.position {
            prev_ship_pos = Some(p);
        }

        // Passive repair tracking: emit `decision/repair` with exact HP delta whenever hull_damage drops.
        if let Some((prev_hd, prev_at)) = prev_hull_damage
            && snap.hull_damage + 0.05 < prev_hd
            && let Some(ref sink) = base_options.log
        {
            sink.write(
                "decision",
                "repair",
                json!({
                    "hull_damage_before": prev_hd,
                    "hull_damage_after": snap.hull_damage,
                    "hp_repaired": prev_hd - snap.hull_damage,
                    "hull_hp": snap.hull_hp,
                    "dt_s": prev_at.elapsed().as_secs_f64(),
                }),
            );
        }
        prev_hull_damage = Some((snap.hull_damage, Instant::now()));

        // Passive post-scan signature strength logging when Pipe 1 fires `scan_finished`.
        if !escape.active
            && signals.take_scan_finished()
            && let Some(ref sink) = base_options.log
            && let Ok(sigs) = client.call("list_signatures", json!({})).await
        {
            sink.write("decision", "scan_event", summarize_scan_signatures(&sigs));
        }

        // Right after a stargate jump the server reports `in_space: true` with `ball_id: null`
        // and `position: null` for 1-3 s while the new solar system loads. Observe-only until
        // the ship's position and ball_id populate so we never act against `[0, 0, 0]`.
        if snap.in_space && snap.ship_ball_id.is_none() && snap.position.is_none() {
            wait_for_system(config, &mut status, &signals).await;
            continue;
        }

        // The client takes no such order before the ship has loaded.
        if std::mem::take(&mut stops_drawing) {
            Box::pin(stop_drawing(client)).await;
        }

        // Staggered `list_overview` (20 s parked / 6 s moving) to keep live dashboard consumers fresh.
        let overview_period = if snap.speed >= CRAFT_PARKED_SPEED_MPS {
            6
        } else {
            20
        };
        if ticks == 1 || ticks.saturating_sub(overview_tick) >= overview_period {
            overview_tick = ticks;
            let _ = client.call("list_overview", json!({})).await;
        }

        // Passive 60 s `get_character_sheet` poll (public API only) for full-precision skills
        // and memories tracking in `watch.ndjson`, plus ascend/crown/memory exclusion decisions.
        // Skipped while an active P0 safety escape is underway so emergency ticks stay minimal.
        if !escape.active
            && last_character_sheet_at
                .is_none_or(|t| t.elapsed() >= CHARACTER_SHEET_POLL_INTERVAL)
        {
            last_character_sheet_at = Some(Instant::now());
            if let Ok(sheet) = client.call("get_character_sheet", json!({})).await
                && let Some(ref sink) = base_options.log
            {
                for ev in character_sheet_tracker.observe(&sheet) {
                    sink.write("decision", "skills_event", ev);
                }
            }
            if let Some(mods) = poll_cache.cached_modules()
                && let Some(ref sink) = base_options.log
            {
                for ev in character_sheet_tracker.observe_modules(mods) {
                    sink.write("decision", "skills_event", ev);
                }
            }
        }

        let mut ws =
            build_live_world_state_from_tick(client, &snap, &extras, &live_overlay, &mut poll_cache)
                .await;
        base_options.no_shade.leave_out(snap.solar_system_id, &mut ws);
        if !ws.no_shade.is_empty()
            && atlas.system_mut(snap.solar_system_id).forget_shades(&ws.no_shade)
            && let Some(ref path) = config.atlas_path
        {
            let _ = atlas.save(path);
        }
        if snap.solar_system_id != 0 {
            atlas.system_mut(snap.solar_system_id).record_sunlight(&ws);
        }
        atlas.populate_world_state(snap.solar_system_id, &mut ws);
        ws.leaves_contacts = escape.active && escape.from_someone;

        // If ship power just came back online (`false -> true`), invalidate cached modules so
        // freshly onlined Leap, Torchlighter, Cast Torch, and Cutting Laser IDs refresh immediately
        // instead of staying stale as `online: false` for up to 60 ticks.
        if !prev_ship_powered && ws.ship_powered {
            poll_cache.invalidate_modules();
            fitted_leap_id = None;
            fitted_miner_id = None;
            fitted_weapon_id = None;
            fitted_weapon_range_m = 0.0;
        }
        prev_ship_powered = ws.ship_powered;

        let nearest_player_name = snap
            .all_players
            .iter()
            .filter(|p| p.distance_m <= 25_000.0)
            .min_by(|a, b| a.distance_m.total_cmp(&b.distance_m))
            .map(|p| p.name.clone());
        for (hit_ts_ms, payload) in signals.drain_combat_messages() {
            let _ = lens_tracker.record_combat_message(
                hit_ts_ms,
                &payload,
                nearest_player_name.as_deref(),
            );
        }
        lens_tracker.prune_stale(now_ms());

        let (hit, locked) = (signals.take_under_fire(), signals.take_locked());
        if hit {
            ws.threats.under_active_fire = true;
            ws.threats.attacking_me = true;
        }
        if locked {
            ws.threats.targeting_me = true;
        }
        let may_rest = snap.is_shaded(limits.sunlit_k) || snap.cannot_move() || escape.rests_here;
        let over = fight.is_over(started.elapsed(), hit || locked, &snap, may_rest);
        let got_away = signals.take_got_away() || over;
        let base_hull = hull_base(&mut baseline_hull, snap.hull_damage, got_away);
        if snap.hull_damage > base_hull + 0.5 {
            ws.threats.hull_damage_rose = true;
        }

        // Before the ContactTracker runs, so that `parked_ok` of a new mission's step counts from its first tick on.
        stack.follow(&mut state, &state_path, &mut goal_failures, &mut status, None, base_options);

        // The stack can have named a step inside a structure only now.
        if is_indoors(&state.goals, snap.solar_system_id) {
            snap.strand();
        }
        let active_parked_ok = active_step_parked_ok(&state.goals, snap.solar_system_id);
        let mut tick_limits = limits.clone();
        tick_limits.parked_ok_limit = active_parked_ok;
        let _ = contacts.evaluate_tick(
            &snap,
            &tick_limits,
            &live_overlay,
            &mut ws,
            base_options.log.as_ref(),
        );

        // Maintain bounded 15-minute anti-repeat memory (`recent_contacts` and
        // `recent_escape_occluders`) so `ghost_world::safety_filter` avoids reusing the same
        // shade rock or revisiting recent hostile contact positions while staying 100% replayable.
        let now_inst = Instant::now();
        recent_escape_occluders
            .retain(|(_, ts)| ts.elapsed().as_secs_f64() <= RECENT_ESCAPE_MEMORY_S);
        recent_contacts.retain(|(_, ts)| ts.elapsed().as_secs_f64() <= RECENT_ESCAPE_MEMORY_S);
        for pl in &ws.nearby_players {
            record_recent_contact_pos(&mut recent_contacts, pl.pos, now_inst);
        }
        if let Some(pos) = ws.threats.attacker_pos {
            record_recent_contact_pos(&mut recent_contacts, pos, now_inst);
        }
        if let Some(pos) = ws.threats.known_hostile_pos {
            record_recent_contact_pos(&mut recent_contacts, pos, now_inst);
        }
        ws.recent_escape_occluders = recent_escape_occluders
            .iter()
            .map(|(id, ts)| (id.clone(), ts.elapsed().as_secs_f64()))
            .collect();
        ws.recent_contacts = recent_contacts
            .iter()
            .map(|(pos, ts)| (*pos, ts.elapsed().as_secs_f64()))
            .collect();

        // Refresh fitted Leap/miner IDs from shared `ghost_world::wire` parsers (live `list_modules`
        // preferred, with `list_abilities` `modules` / `abilities` fallback).
        if ticks == 1 || fitted_leap_id.is_none() || fitted_weapon_id.is_none() {
            if fitted_leap_id.is_none() {
                fitted_leap_id = poll_cache.leap_module_id();
                if fitted_leap_id.is_none()
                    && let Some(ref ab) = extras.abilities
                {
                    fitted_leap_id = ghost_world::wire::parse_abilities(ab).leap_module_id;
                }
            }
            if fitted_miner_id.is_none() {
                fitted_miner_id = poll_cache.beam_module_id().cloned();
            }
            if fitted_weapon_id.is_none() {
                let weapon = poll_cache.weapon_module();
                fitted_weapon_id = weapon.as_ref().map(|weapon| weapon.module_id.clone());
                fitted_weapon_range_m = weapon.as_ref().map_or(0.0, |weapon| weapon.range_m);
                fitted_weapon_aimed = weapon.is_some_and(|weapon| weapon.aimed);
            }
        }

        // Persist verified shade observations (< 50 K) into local Atlas automatically. A ship that flies on
        // is past the place, or past the shade, by the time its temperature is read.
        if snap.solar_system_id != 0
            && snap.external_k < CRAFT_VERIFIED_SHADE_K
            && snap.speed < CRAFT_PARKED_SPEED_MPS
            && let Some(pos) = snap.position
        {
            let sys = atlas.system_mut(snap.solar_system_id);
            if !ws.suns.is_empty() {
                sys.record_stars(&ws.suns, now_ms());
            }
            sys.record_verified_shade(ghost_world::atlas::AtlasShade {
                point: pos,
                occluder_ball_id: String::new(),
                occluder_type_name: "verified_shade".into(),
                external_k: snap.external_k,
                verified_ms: now_ms(),
                notes: "arbiter".into(),
            });
            if let Some(ref ap) = config.atlas_path {
                let _ = atlas.save(ap);
            }
        }

        // Compute live fuel + production headroom from bays and cached cargo so both periodic
        // `decision/fuel_headroom` telemetry and pre-emptive Emergency Printer fuel synthesis
        // (`r300` Field Fuel / `r73` Oxidiser) have up-to-date numbers without extra cargo RPCs.
        let tick_return_casts =
            live_overlay
                .fuel
                .estimate_return_casts(snap.solar_system_id, snap.position, false);
        let tick_headroom = snap.fuel.zip(poll_cache.cached_cargo()).map(|(fuel_kg, cargo)| {
            compute_fuel_headroom(
                fuel_kg,
                Some(cargo),
                live_overlay.fuel.effective_per_cast_kg(),
                tick_return_casts,
                live_overlay.fuel.effective_escape_reserve_kg(),
            )
        });
        let want_auto_fuel_print = live_overlay.fuel.effective_auto_print()
            && (tick_headroom
                .as_ref()
                .is_some_and(|h| h.recommended_print.is_some())
                || auto_fuel_printer_job.is_some());

        // Refresh industry job states on tick 1, industry_job_ready event, or every 30 s when
        // any CraftOrder goal or pre-emptive fuel print is active.
        let has_craft = state.goals.iter().any(|g| goal_contains_craft(&g.goal));
        if (has_craft || want_auto_fuel_print)
            && (ticks == 1
                || industry_wakeup
                || last_industry_tick == 0
                || ticks.saturating_sub(last_industry_tick) >= 30)
            && let Ok(ind) = client.call("list_industry", json!({})).await
        {
            last_industry_tick = ticks;
            industry_slots = parse_industry_slots(&ind);
        }

        // Refresh cargo counts when any HarvestQuota goal is active (staggered every 10 ticks).
        if state.goals.iter().any(|g| goal_contains_harvest(&g.goal))
            && (ticks == 1 || ticks.is_multiple_of(10))
            && let Ok(cargo) = client.call("list_cargo", json!({})).await
        {
            cargo_counts.clear();
            for item in cargo["items"].as_array().into_iter().flatten() {
                if let Some(name) = item["type_name"].as_str() {
                    let qty = item["quantity"].as_f64().unwrap_or(0.0).max(0.0) as u64;
                    *cargo_counts.entry(name.to_ascii_lowercase()).or_insert(0) += qty;
                }
            }
        }

        let mut tick_env = env;
        tick_env.parked_ok = active_parked_ok.filter(|_| snap.danger.is_none() && !snap.stranded);
        let chain_state = chain(&ws, &tick_env, &cal);
        if let Some(ref sink) = base_options.log {
            let ck = match &chain_state {
                ChainState::Closed { best_backup, .. } => {
                    format!("Closed:{:?}", best_backup.primitive)
                }
                ChainState::Open { contact, plan, .. } => {
                    format!("Open:{contact:?}:{:?}", plan.as_ref().map(|p| &p.primitive))
                }
            };
            if last_chain_key.as_deref() != Some(ck.as_str()) {
                last_chain_key = Some(ck);
                sink.write_chain_snapshot("arbiter_chain", None, &ws, &tick_env, &chain_state);
            }
        }

        // Kleppmann lease-reclaim fence: if Pipe 2 re-claimed after a client freeze, observe-only
        // on this tick so the next tick acts strictly on fresh post-freeze state.
        if heartbeat.take_reclaimed() {
            status.last_event = Some("lease_reclaimed_reobserving".into());
            write_daemon_status(&config.status_file, &status);
            continue;
        }

        let craft_held_reason =
            craft_player_hold(&snap, ws.docked, &live_overlay.avoid_pilots).map(|(_, r)| r.to_owned());

        let active_duel_assessment = duel_policy
            .as_deref()
            .and_then(|p| assess_live_duel(p, now_ms(), &snap, &ws, &lens_tracker));
        if let Some(ref duel) = active_duel_assessment
            && let Some(ref sink) = base_options.log
        {
            let dk = format!(
                "{}:{}:{}:{}:{}",
                duel.attacker_name,
                duel.gate_pass,
                duel.action.as_str(),
                duel.lens_update.best_lens.key(),
                duel.lens_update.hits_used
            );
            if last_duel_gate_key.as_deref() != Some(dk.as_str()) {
                last_duel_gate_key = Some(dk);
                sink.write("decision", "duel_gate", json!(duel));
            }
        }

        let effective_fight_back = base_options.fight_back
            || config.fight_back
            || live_overlay.fight_back.unwrap_or(false);
        let mut tick_escape_options = base_options.clone();
        tick_escape_options.duel_policy = duel_policy.clone();
        tick_escape_options.fight_back = effective_fight_back;

        let mut world = ArbiterWorld {
            tick: ticks,
            now_ms: now_ms(),
            snap,
            ws,
            chain_state,
            industry: industry_slots.clone(),
            cargo_counts: cargo_counts.clone(),
            fitted_leap_id: fitted_leap_id.clone(),
            fitted_miner_id: fitted_miner_id.clone(),
            fitted_weapon_id: fitted_weapon_id.clone(),
            fitted_weapon_range_m,
            fitted_weapon_aimed,
            has_cast_gear: poll_cache.has_casting_gear(),
            craft_held_reason,
            ship_is_busy: false,
            active_duel_assessment,
        };

        // No leg of this session holds a Leap that was already running, so nothing would let it go,
        // and the game refuses every fly_to until something does.
        if ticks == 1 && world.ws.leaping {
            let _ = client.call("stop", json!({})).await;
        }

        // 2. P0 SAFETY SHIELD (TCAS/Simplex): always evaluated first, never blocking.
        let mut proposals = Vec::new();
        let mut blocked_slots = HashSet::new();
        let was_escaping = escape.active;

        // An escape begins by calling off a plotted cast.
        if escape_needed(&world, base_hull, &tick_escape_options.limits) {
            if !was_escaping || cast_plotted {
                cast_plotted = is_cast_plotted(client).await;
            }
            world.ws.cast_plotted = cast_plotted;
        }

        escape.goal_flies_on = want_ship(&state.goals, world.snap.solar_system_id).any(|goal| flies_on(&goal.goal));
        if hit || locked || !world.snap.aggressors.is_empty() {
            escape.has_fled = false;
        }
        escape.rests_here = escape.has_fled && is_safe_but_hurt(&world.ws, &tick_env, &cal);
        match escape.tick(&world, base_hull, &tick_escape_options) {
            EscapeTick::Nominal => {}
            EscapeTick::Active {
                proposals: p0,
                blocked_slots: blk,
                contact_label,
                reason,
            } => {
                if !was_escaping {
                    guard_escapes += 1;
                    status.guard_escapes = guard_escapes;
                    status.last_event = Some(format!("escape: {contact_label}"));
                    dispatch_hooks(
                        &config.hooks,
                        "contact_open",
                        &json!({"contact": contact_label, "reason": reason}),
                    );
                    // When a P0 escape fires on a sunlit site before a queued `Step::Harvest` can
                    // run, capture a quick read-only rock + signature snapshot so `watch.ndjson`
                    // still logs `decision/harvest_search` instead of leaving the site unrecorded.
                    if let Some(ref sink) = base_options.log
                        && let Some((wanted_kind, search_range_m)) =
                            pending_foreground_harvest_info(&state.goals)
                    {
                        let batch = client
                            .call_batch(&[
                                (
                                    "list_nearby",
                                    json!({"distance": search_range_m, "skip_category_ids": [2]}),
                                ),
                                ("list_overview", json!({"limit": 200})),
                                ("list_signatures", json!({})),
                            ])
                            .await;
                        if let Ok(mut reps) = batch {
                            let sigs = reps.pop().and_then(Result::ok);
                            let ov = reps.pop().and_then(Result::ok);
                            let nb = reps
                                .pop()
                                .and_then(Result::ok)
                                .unwrap_or_else(|| json!({"objects": []}));
                            let payload = crate::exec::harvest::summarize_harvest_site_snapshot(
                                &wanted_kind,
                                search_range_m,
                                &nb,
                                ov.as_ref(),
                                sigs.as_ref(),
                                Some(contact_label.as_str()),
                            );
                            sink.write("decision", "harvest_search", payload);
                        }
                    }
                }
                if let ChainState::Open { plan: Some(ref p), .. } = world.chain_state {
                    let occ = match &p.primitive {
                        BackupPrimitive::Shade {
                            occluder_ball_id, ..
                        } if !occluder_ball_id.is_empty() => Some(occluder_ball_id.clone()),
                        BackupPrimitive::AwayThenShade {
                            shade_occluder_id: Some(id),
                            ..
                        } if !id.is_empty() => Some(id.clone()),
                        _ => None,
                    };
                    if let Some(id) = occ {
                        active_escape_occluder = Some(id);
                    }
                }
                // Emit `decision/heat_guard` when sunlit and no backup/salve can resolve heat,
                // matching external alarm consumers (`ghost-alarm`'s `guard` alarm).
                let no_backup = matches!(
                    world.chain_state,
                    ChainState::Open { plan: None, .. }
                );
                if no_backup && !world.snap.is_shaded(limits.sunlit_k) && !heat_guard_reported {
                    heat_guard_reported = true;
                    if let Some(ref sink) = base_options.log {
                        let action = if world.ws.thermal_salves == 0 {
                            "no_salve"
                        } else {
                            "stuck"
                        };
                        sink.write(
                            "decision",
                            "heat_guard",
                            json!({"action": action, "reason": reason}),
                        );
                    }
                }
                proposals.extend(p0);
                blocked_slots.extend(blk);
            }
            EscapeTick::Resolved {
                drop_foreground,
                stepped_aside,
                contact_label,
            } => {
                heat_guard_reported = false;
                if let Some(occ_id) = active_escape_occluder.take() {
                    record_recent_escape_occluder(&mut recent_escape_occluders, occ_id, Instant::now());
                }
                sync_recent_escape_points(&mut state);
                if drop_foreground || stepped_aside {
                    let is_dropped = |g: &ActiveGoal| {
                        !g.background && !g.repeats() && (drop_foreground || goes_to_a_place(&g.goal))
                    };
                    let (dropped_fg, kept): (Vec<_>, Vec<_>) = state.goals.drain(..).partition(is_dropped);
                    state.goals = kept;
                    if dropped_fg.is_empty() {
                        let what = if drop_foreground { "dropped_foreground" } else { "resuming" };
                        status.last_event = Some(format!("escape_resolved_{what}"));
                    } else {
                        for dropped in dropped_fg {
                            if let Some(sha) = dropped.mission_sha256 {
                                state
                                    .completed_missions
                                    .insert(format!("{}:{sha}", dropped.id));
                            }
                            goal_failures.remove(&dropped.id);
                            let err_text = format!("displaced by escape {contact_label}");
                            status.last_event = Some(format!("goal_failed: {}", dropped.id));
                            let payload = json!({
                                "goal_id": dropped.id,
                                "attempts": 1,
                                "displaced_by_escape": true,
                                "contact": contact_label,
                                "error": err_text,
                            });
                            if let Some(ref sink) = base_options.log {
                                sink.write("decision", "goal_failed", payload.clone());
                            }
                            dispatch_hooks(&config.hooks, "goal_failed", &payload);
                        }
                    }
                    // A round that comes back is not given up, but one that this has interrupted does not go on.
                    let flies_out = |g: &&ActiveGoal| drop_foreground && g.repeats() && !g.comes_home();
                    let rounds: Vec<_> = state.goals.iter().filter(flies_out).map(|g| g.id.clone()).collect();
                    for id in rounds {
                        let Some(failure) = goal_failures.remove(&id) else { continue };
                        let why = format!("displaced by escape {contact_label}");
                        let system = world.snap.solar_system_id;
                        book_round(&mut state, &id, Err(&why), failure.started_ms, system, base_options);
                    }
                } else {
                    status.last_event = Some("escape_resolved_resuming".into());
                }
                let _ = state.save(&state_path);
                write_daemon_status(&config.status_file, &status);
                dispatch_hooks(
                    &config.hooks,
                    "guard_escape",
                    &json!({"resolved": true, "dropped_foreground": drop_foreground, "contact": contact_label}),
                );
            }
        }

        // 2.5 SAFE BINARY-SWAP HANDOFF: when `gmind daemon swap` is requested, wait until P0
        //     safety is nominal (chain closed, not escaping) and no non-idempotent intent is in
        //     flight, then stop, flush daemon_state.json + atlas, clear control file, and exit 0
        //     so Windows unlocks gmind.exe cleanly for replacement and relaunch.
        if let Some(swap_reason) = swap_requested(&config.control_file) {
            let safe_for_swap = !escape.active
                && matches!(world.chain_state, ChainState::Closed { .. })
                && state.pending_intent.is_none();
            if safe_for_swap {
                stop_own_flight(client).await;
                clear_control_file(&config.control_file);
                let _ = state.save(&state_path);
                if let Some(ref ap) = config.atlas_path {
                    let _ = atlas.save(ap);
                }
                status.state = "ready_for_swap".into();
                status.updated_ms = now_ms();
                status.last_event = Some(format!("swap: {swap_reason}"));
                write_daemon_status(&config.status_file, &status);
                dispatch_hooks(&config.hooks, "swap", &json!({"reason": swap_reason}));
                return Ok(DaemonReport {
                    ticks,
                    guard_escapes,
                    stack_runs: status.stack_runs,
                    stopped_cleanly: true,
                    stop_reason: Some(format!("swap: {swap_reason}")),
                });
            } else {
                status.last_event = Some("swap_waiting_for_safe_boundary".into());
            }
        }

        // 2.6 EMERGENCY PARK-NOW CONTROL (P1) & POST-FAILURE SHADE RECOVERY:
        //     - Explicit `gmind daemon park` preempts all missions, flies to shade, and holds.
        //     - After a `goal_failed` leaves the daemon idle in sunlight, seek shade automatically
        //       until shaded (clearing once shade is reached so future missions can run), unless the
        //       ship cannot move.
        let explicit_park = park_requested(&config.control_file);
        if explicit_park.is_none()
            && seek_shade_after_failure.is_some()
            && (world.snap.is_shaded(limits.sunlit_k) || world.is_held_still())
        {
            seek_shade_after_failure = None;
        }
        let park_reason = explicit_park.clone().or_else(|| seek_shade_after_failure.clone());
        if let Some(ref reason) = park_reason {
            if explicit_park.is_some() && !state.goals.is_empty() {
                state.goals.clear();
                let _ = state.save(&state_path);
            }
            if explicit_park.is_some() && !park_announced {
                park_announced = true;
                if let Some(ref sink) = base_options.log {
                    sink.write("decision", "park", json!({"reason": reason}));
                }
                dispatch_hooks(&config.hooks, "park", &json!({"reason": reason}));
            }
            blocked_slots.insert(ResourceSlot::MinerOrWeapon);
            blocked_slots.insert(ResourceSlot::CargoTransfer);
            if world.fitted_miner_id.is_some() {
                proposals.push(CommandProposal {
                    priority: 1,
                    goal_id: "P1:park".into(),
                    resource: ResourceSlot::MinerOrWeapon,
                    command: ShipCommand::StopMining,
                    reason: format!("stop mining for emergency park: {reason}"),
                    non_idempotent_op: None,
                });
            }
            if !escape.active {
                if world.snap.is_shaded(limits.sunlit_k) {
                    status.state = "parked_in_shade".into();
                    status.last_event = Some(format!("park: {reason}"));
                    if world.snap.speed > 2.0 {
                        proposals.push(CommandProposal {
                            priority: 1,
                            goal_id: "P1:park".into(),
                            resource: ResourceSlot::HullMotion,
                            command: ShipCommand::Stop,
                            reason: format!("hold stationary in shade ({reason})"),
                            non_idempotent_op: None,
                        });
                    }
                } else {
                    status.state = "parking_to_shade".into();
                    status.last_event = Some(format!("park: seeking shade ({reason})"));
                    let backup = evaluate_backup_decision(&world.ws).1;
                    if let Some(b) = backup {
                        if b.use_thermal_salve && world.ws.thermal_salves > 0 {
                            proposals.push(CommandProposal {
                                priority: 1,
                                goal_id: "P1:park".into(),
                                resource: ResourceSlot::ShipSystem,
                                command: ShipCommand::UseConsumable {
                                    type_name: "Thermal Salve".into(),
                                },
                                reason: "wrap Thermal Salve while parking to shade".into(),
                                non_idempotent_op: Some("use_item:Thermal Salve".into()),
                            });
                        }
                        if should_cast_out_of_heat(&world.ws, &b) {
                            proposals.push(CommandProposal {
                                priority: 1,
                                goal_id: "P1:park".into(),
                                resource: ResourceSlot::CastSlot,
                                command: ShipCommand::EscapeCast,
                                reason: format!("park cast to cold space ({reason})"),
                                non_idempotent_op: Some("cast_commit".into()),
                            });
                        } else {
                            let dest = match b.primitive {
                                BackupPrimitive::Shade { point, .. } => Some(point),
                                BackupPrimitive::AwayThenShade { shade_point, .. } => {
                                    Some(shade_point)
                                }
                                BackupPrimitive::Hold => world.nearest_shade_point(),
                            };
                            if let Some(pt) = dest {
                                let here = world.snap.position.unwrap_or(world.ws.pos);
                                let dist = norm(sub(pt, here));
                                let (wp, go_around) = if let Some(ref hook) =
                                    base_options.detour_hook
                                    && let Ok(reply) = hook.query(&DetourQuery {
                                        solar_system_id: world.snap.solar_system_id,
                                        from: here,
                                        to: pt,
                                        ship_radius_m: world.ws.ship_radius_m.max(28.0),
                                        surroundings: None,
                                    }) {
                                    match reply {
                                        DetourReply::LeapVia { point: via } => (via, false),
                                        DetourReply::RockPath { waypoints }
                                            if !waypoints.is_empty() =>
                                        {
                                            (waypoints[0], false)
                                        }
                                        _ => (pt, true),
                                    }
                                } else {
                                    (pt, true)
                                };
                                let activate_leap = dist >= BACKUP_LEAP_MIN_DISTANCE_M
                                    && should_use_leap(&world, dist);
                                proposals.push(CommandProposal {
                                    priority: 1,
                                    goal_id: "P1:park".into(),
                                    resource: ResourceSlot::HullMotion,
                                    command: ShipCommand::FlyToPoint {
                                        point: wp,
                                        distance: SHADE_GAP_M,
                                        go_around: go_around && !activate_leap,
                                        activate_leap,
                                        into_shade: wp == pt,
                                    },
                                    reason: format!("park fly to shade ({dist:.0} m, {reason})"),
                                    non_idempotent_op: None,
                                });
                            } else if world.snap.speed > 2.0 {
                                proposals.push(CommandProposal {
                                    priority: 1,
                                    goal_id: "P1:park".into(),
                                    resource: ResourceSlot::HullMotion,
                                    command: ShipCommand::Stop,
                                    reason: format!("park stop (no shade found: {reason})"),
                                    non_idempotent_op: None,
                                });
                            }
                        }
                    } else if world.snap.speed > 2.0 {
                        proposals.push(CommandProposal {
                            priority: 1,
                            goal_id: "P1:park".into(),
                            resource: ResourceSlot::HullMotion,
                            command: ShipCommand::Stop,
                            reason: format!("park stop (no shade found: {reason})"),
                            non_idempotent_op: None,
                        });
                    }
                }
            }
        } else {
            park_announced = false;
            if matches!(status.state.as_str(), "parked_in_shade" | "parking_to_shade") {
                status.state = "arbiter".into();
            }
        }

        // 2.7 FUEL, PRODUCTION HEADROOM & POWER WATCH (P1):
        //     - Keeps fuel bays topped up from cargo D-Fuel and restores ship power if bays ran dry.
        //     - Emits periodic `decision/fuel_headroom` (every 3 min or on bingo state change) and
        //       fires `decision/fuel_low` + `fuel_low` hook when total ready + producible headroom
        //       drops below the trip-home + escape reserve floor.
        //     - Pre-emptively queues `r300` Field Fuel (D-Fuel) or `r73` Oxidiser prints on an idle
        //       Emergency Printer in the background during flight or waits when ready fuel falls
        //       below 1.5x trip-home estimate (respecting the 5-runs-per-job cap).
        if !escape.active
            && let Some(fuel_kg) = world.snap.fuel
        {
            let cargo_fuel = poll_cache.cached_cargo_fuel_kg();
            if !world.ws.ship_powered && fuel_kg > 10.0 {
                proposals.push(CommandProposal {
                    priority: 1,
                    goal_id: "P1:fuel_guard".into(),
                    resource: ResourceSlot::ShipSystem,
                    command: ShipCommand::SetShipPower { powered: true },
                    reason: format!("restore ship power (fuel={fuel_kg:.0} kg, ship_powered=false)"),
                    non_idempotent_op: None,
                });
                if let Some(ref sink) = base_options.log {
                    sink.write(
                        "decision",
                        "fuel_guard",
                        json!({"action": "power_on", "fuel_kg": fuel_kg}),
                    );
                }
            } else if fuel_kg < FUEL_GUARD_LOW_KG
                && cargo_fuel.is_some_and(|cf| cf > 0.0)
                && (last_auto_refuel_tick == 0 || ticks.saturating_sub(last_auto_refuel_tick) >= 10)
            {
                last_auto_refuel_tick = ticks;
                let cf = cargo_fuel.unwrap_or(0.0);
                proposals.push(CommandProposal {
                    priority: 1,
                    goal_id: "P1:fuel_guard".into(),
                    resource: ResourceSlot::ShipSystem,
                    command: ShipCommand::Refuel {
                        amount: None,
                        fuel_type: None,
                        to_kg: None,
                    },
                    reason: format!(
                        "auto-refuel bays ({fuel_kg:.0} kg < {FUEL_GUARD_LOW_KG:.0} kg; {cf:.0} kg fuel in cargo)"
                    ),
                    non_idempotent_op: None,
                });
                if let Some(ref sink) = base_options.log {
                    sink.write(
                        "decision",
                        "fuel_guard",
                        json!({"action": "refuel", "fuel_kg": fuel_kg, "cargo_fuel_kg": cf}),
                    );
                }
            }

            if let Some(ref headroom) = tick_headroom {
                let bingo_changed = last_below_bingo != Some(headroom.below_bingo);
                let due_headroom_log = bingo_changed
                    || last_fuel_headroom_at
                        .is_none_or(|t| t.elapsed() >= FUEL_HEADROOM_LOG_INTERVAL);
                if due_headroom_log {
                    last_fuel_headroom_at = Some(Instant::now());
                    last_below_bingo = Some(headroom.below_bingo);
                    if let Some(ref sink) = base_options.log {
                        sink.write("decision", "fuel_headroom", json!(headroom));
                    }
                }

                // Trigger `fuel_low` when total headroom (ready + producible) drops below the
                // bingo floor (trip home + escape reserve) OR below legacy next-cast reserve when
                // no producible fuel is aboard.
                let low_headroom = headroom.below_bingo
                    || (headroom.total_fuel_kg < FUEL_CAST_RESERVE_KG);
                if low_headroom {
                    if !fuel_low_reported {
                        fuel_low_reported = true;
                        let payload = json!({
                            "fuel_kg": headroom.bay_fuel_kg,
                            "cargo_fuel_kg": headroom.cargo_dfuel_kg,
                            "ready_fuel_kg": headroom.ready_fuel_kg,
                            "producible_dfuel_kg": headroom.producible_dfuel_kg,
                            "total_fuel_kg": headroom.total_fuel_kg,
                            "trip_home_kg": headroom.trip_home_kg,
                            "escape_reserve_kg": headroom.escape_reserve_kg,
                            "bingo_floor_kg": headroom.bingo_floor_kg,
                            "total_casts": headroom.total_casts,
                            "casts_above_bingo": headroom.casts_above_bingo,
                            "reason": "total ready + producible fuel headroom below trip-home bingo floor",
                        });
                        if let Some(ref sink) = base_options.log {
                            sink.write("decision", "fuel_low", payload.clone());
                        }
                        dispatch_hooks(&config.hooks, "fuel_low", &payload);
                    }
                } else {
                    fuel_low_reported = false;
                }

                // Background pre-emptive Emergency Printer fuel synthesis on free `Printer` slot.
                if live_overlay.fuel.effective_auto_print()
                    && let Some(slot) = world.find_printer(FUEL_PRINTER)
                {
                    let machine_key = format!("type:{}", slot.type_name.to_ascii_lowercase());
                    let active_fuel_recipe = auto_fuel_printer_job
                        .as_ref()
                        .filter(|(k, _)| k == &machine_key)
                        .map(|(_, rid)| *rid)
                        .or_else(|| {
                            state
                                .active_jobs
                                .get(&machine_key)
                                .copied()
                                .filter(|&rid| rid == RECIPE_FIELD_FUEL_ID || rid == RECIPE_OXIDISER_ID)
                        });
                    if slot.state == IndustryJobState::Ready
                        && let Some(rid) = active_fuel_recipe
                    {
                        proposals.push(CommandProposal {
                            priority: 1,
                            goal_id: "P1:fuel_print".into(),
                            resource: slot.resource(),
                            command: ShipCommand::CollectCraft {
                                machine_key,
                                recipe_id: rid,
                                fit: false,
                            },
                            reason: format!(
                                "collect pre-emptive fuel print (recipe {rid})"
                            ),
                            non_idempotent_op: None,
                        });
                    } else if slot.state == IndustryJobState::Idle
                        && let Some(action) = headroom.recommended_print
                        && (last_auto_print_tick == 0
                            || ticks.saturating_sub(last_auto_print_tick) >= 10)
                    {
                        last_auto_print_tick = ticks;
                        let rid = action.recipe_id();
                        let runs = action.runs();
                        proposals.push(CommandProposal {
                            priority: 1,
                            goal_id: "P1:fuel_print".into(),
                            resource: slot.resource(),
                            command: ShipCommand::StartCraft {
                                machine_key: machine_key.clone(),
                                recipe_id: rid,
                                runs,
                                keep: Vec::new(),
                            },
                            reason: format!(
                                "pre-emptive fuel print r{rid} x{runs} (ready {:.0} kg < trigger {:.0} kg)",
                                headroom.ready_fuel_kg, headroom.preemptive_trigger_kg
                            ),
                            non_idempotent_op: Some(format!("start_job:{machine_key}:{rid}")),
                        });
                        if let Some(ref sink) = base_options.log {
                            sink.write(
                                "decision",
                                "fuel_print",
                                json!({
                                    "machine": machine_key,
                                    "recipe_id": rid,
                                    "runs": runs,
                                    "ready_fuel_kg": headroom.ready_fuel_kg,
                                    "preemptive_trigger_kg": headroom.preemptive_trigger_kg,
                                    "oxidiser_units": headroom.oxidiser_units,
                                    "combustible_kg": headroom.combustible_kg,
                                    "electrolysis_kg": headroom.electrolysis_kg,
                                }),
                            );
                        }
                    }
                }
            }
        }

        // The game refuses every flight of a ship that cannot move, so in danger it stays, as behind its shield.
        let mut stays = "";
        if world.is_held_still() {
            let orders = proposals.len();
            proposals.retain(|order| order.resource != ResourceSlot::HullMotion);
            if proposals.len() < orders {
                (stays, escape.last_escape_fly) = ("the ship cannot move and stays where it is", None);
            }
        }
        client.log_change("held_still", stays, json!({"reason": stays}));

        // 3. P2..PN GOALS: evaluate every active goal in priority order against live ArbiterWorld
        //    (suppressed while emergency park-now hold or post-jump Strain settle hold is active).
        let mut completed_indices = Vec::new();
        if park_reason.is_none() {
            let first = want_ship(&state.goals, world.snap.solar_system_id).next().map(|goal| goal.id.clone());
            for (idx, g) in state.goals.iter_mut().enumerate() {
                // A round has to wait until it is due, and while a mission before it waits in the middle of its way, for
                // a print or for charge, because the round would leave the ship in another place.
                if g.repeats() && first.as_ref() != Some(&g.id) {
                    continue;
                }
                match g.tick(&world, &state.delivered, base_options) {
                    GoalTick::Propose(mut props) => proposals.append(&mut props),
                    GoalTick::Done => completed_indices.push(idx),
                    GoalTick::Blocked(_) => {}
                }
            }
        }

        // Retire completed goals and persist level-triggered completion keys.
        if !completed_indices.is_empty() {
            for idx in completed_indices.into_iter().rev() {
                let done = retire(&mut state, idx, &mut status, base_options);
                dispatch_hooks(&config.hooks, "stack_complete", &done);
            }
            let _ = state.save(&state_path);
        }

        // Emit `decision/mode` on mode transitions ("Escape" | "Mission" | "Rest") for budget/alarm parity.
        let next_mode: &'static str = if escape.active {
            "Escape"
        } else if state.goals.iter().any(|goal| goal.rests_until(Some(world.snap.solar_system_id)).is_none()) {
            "Mission"
        } else {
            "Rest"
        };
        if next_mode != current_mode {
            if let Some(ref sink) = base_options.log {
                sink.write(
                    "decision",
                    "mode",
                    json!({"from": current_mode, "to": next_mode}),
                );
            }
            current_mode = next_mode;
        }

        // Orders need the lease, and the lease task to keep it. Without one the next session starts over.
        anyhow::ensure!(!heartbeat.is_lost(), "the writer lease is no longer held");

        // 4. ARBITRATE: at most ONE command per ResourceSlot per tick, strict priority order.
        let mut winners = arbitrate(proposals, &blocked_slots);
        let mut under_way = !winners.is_empty();
        if under_way && !client.holds_lease() {
            let refused = client.try_claim(DAEMON_CONTROLLER_ID, DAEMON_LEASE_TTL_S).await.err();
            let why = refused.map(|error| format!("{error:#}")).unwrap_or_default();
            client.log_change("lease", &why, json!({"claimed": why.is_empty(), "error": why}));
            // Another program acts on the ship, so the next look decides anew.
            if !why.is_empty() {
                status.last_event = Some(format!("waiting to act: {why}"));
                winners.clear();
                escape.forget_orders();
            }
        }
        flown |= winners.iter().any(|win| matches!(win.resource, ResourceSlot::HullMotion | ResourceSlot::CastSlot));

        // What cannot be done beside a step goes before the next one: what the game refused there, because only here
        // does a refusal count, so that an order it never takes ends its goal, and what is to be fitted.
        winners.sort_by_key(|win| {
            let is_to_fit = matches!(win.command, ShipCommand::CollectCraft { fit: true, .. });
            win.priority > 1 && !is_to_fit && !refused_beside.contains(&win.goal_id)
        });
        let mut machines_went_on = false;

        // 5. ACTUATE: execute winning commands sequentially on our single owner pipe.
        for win in winners {
            // An order to a machine can take seconds, and a Leap has to be let go of on time.
            let has_no_time = leap_leg.is_some() || machines_went_on;
            if has_no_time && matches!(win.resource, ResourceSlot::Printer { .. }) {
                continue;
            }
            let mut blocked = None;
            // A goal repeats its flight every tick until it arrives, and each order starts it anew.
            if let ShipCommand::FlyToPoint { point, distance, go_around, into_shade, .. } = win.command {
                if leap_leg.as_ref().is_some_and(|leap| leap.goal_id == win.goal_id) {
                    continue;
                }
                let gap_m = distance.max(SAME_FLIGHT_M);
                let same = |to: Vec3, around: bool| around == go_around && norm(sub(point, to)) <= gap_m;
                if ordered_flight.is_some_and(|(to, around)| same(to, around)) {
                    let Some(end) = flight_end(client).await else {
                        continue;
                    };
                    let is_blocked = end.starts_with("blocked");
                    // The ship stands where it was to find shade, or gets no nearer, and is in the sun all the
                    // same. So the next look has to find it another place.
                    if into_shade
                        && (is_blocked || end.starts_with("arrived"))
                        && !world.snap.is_shaded(limits.sunlit_k)
                    {
                        // (the game calls a flight over while the ship still does up to 27 m/s)
                        if world.snap.speed < 1.0 {
                            base_options.no_shade.add(client, Some(&win.goal_id), &world.snap, point, &end);
                            escape.last_escape_fly = None;
                        }
                        continue;
                    }
                    blocked = is_blocked.then_some(end);
                }
            }
            let moves_ship = matches!(win.resource, ResourceSlot::HullMotion | ResourceSlot::CastSlot)
                || matches!(win.command, ShipCommand::ExecuteStep { .. } | ShipCommand::Refuel { .. });
            if moves_ship {
                ordered_flight = None;
                if let Some(mut leap) = leap_leg.take() {
                    leap.leg.release(client).await;
                }
            }
            log_order(&state.goals, &win, base_options);
            if let Some(ref op) = win.non_idempotent_op {
                state.pending_intent = Some(PendingIntent {
                    goal_id: win.goal_id.clone(),
                    op: op.clone(),
                    started_ms: now_ms(),
                });
                let _ = state.save(&state_path);
            }

            let mut step_options = exec_options.clone();
            step_options.atlas = Some(atlas.clone());
            // The daemon queues `bingo-home` and P0/P1 goals itself, so having no entry in the stack
            // manifest must not interrupt them.
            step_options.exempt_from_bingo = win.goal_id == "bingo-home";
            if !step_options.exempt_from_bingo
                && !win.goal_id.starts_with("P0:")
                && !win.goal_id.starts_with("P1:")
            {
                step_options.active_goal_id = Some(win.goal_id.clone());
            }

            let started_ms = now_ms();
            let exec_res = match blocked {
                Some(end) if step_options.active_goal_id.is_some() => Err(anyhow!("the flight ended {end}")),
                _ => {
                    let command = &win.command;
                    let step = Box::pin(execute_arbiter_command(client, &world, command, base_hull, &step_options));
                    // Such a step can keep this loop for minutes, and the machines go on meanwhile.
                    let is_long = match command {
                        ShipCommand::JumpGate { .. } => true,
                        ShipCommand::ExecuteStep { step, .. } => !step.works_machines(),
                        _ => false,
                    };
                    if is_long && step_options.active_goal_id.is_some() {
                        let work = MachineWork {
                            state: &mut state,
                            state_path: &state_path,
                            failures: &mut goal_failures,
                            slots: &mut industry_slots,
                            stack: &mut stack,
                            status: &mut status,
                            flying: &win.goal_id,
                            world: &world,
                            wants_fuel: want_auto_fuel_print,
                            options: base_options,
                            signals: &signals,
                        };
                        let flown = Box::pin(work.beside(step, connect)).await;
                        (machines_went_on, refused_beside) = (flown.looked, flown.refused);
                        for done in &flown.done {
                            dispatch_hooks(&config.hooks, "stack_complete", done);
                        }
                        flown.step
                    } else {
                        step.await
                    }
                }
            };

            match exec_res {
                Ok(found) => {
                    // The order of a flight is not its arrival.
                    if !matches!(win.command, ShipCommand::FlyToPoint { .. }) {
                        goal_failures.remove(&win.goal_id);
                    }
                    match &win.command {
                        ShipCommand::CollectCraft { machine_key, .. } => {
                            if auto_fuel_printer_job.as_ref().is_some_and(|(key, _)| key == machine_key) {
                                auto_fuel_printer_job = None;
                            }
                            book_craft(&mut state, &mut industry_slots, &win, base_options);
                        }
                        ShipCommand::StartCraft { machine_key, recipe_id, .. } => {
                            if win.goal_id == "P1:fuel_print" {
                                auto_fuel_printer_job = Some((machine_key.clone(), *recipe_id));
                            }
                            book_craft(&mut state, &mut industry_slots, &win, base_options);
                        }
                        ShipCommand::FlyToPoint {
                            point,
                            distance,
                            activate_leap: true,
                            ..
                        } => {
                            if let Some(id) = world.fitted_leap_id.clone() {
                                let under_fire = close_armed_attacker_needs_leap_first(
                                    &world.ws,
                                    !world.snap.aggressors.is_empty(),
                                );
                                let leg = if under_fire {
                                    LeapLeg::away(client, id, *point, &exec_options).await
                                } else {
                                    LeapLeg::toward(client, id, *point, *distance, &exec_options).await
                                };
                                let goal_id = win.goal_id.clone();
                                let leap = LeapUnderWay { goal_id, leg, due: Instant::now() };
                                leap_leg = leap.look(client, base_options).await;
                            }
                        }
                        ShipCommand::FlyToPoint { point, go_around, .. } => {
                            ordered_flight = Some((*point, *go_around));
                        }
                        ShipCommand::SetShipPower { powered: true } => {
                            poll_cache.invalidate_modules();
                            fitted_leap_id = None;
                            fitted_miner_id = None;
                        }
                        ShipCommand::UseConsumable { type_name } => {
                            mark_one_shot_goal_completed(&mut state.goals, &win.goal_id);
                            if type_name.eq_ignore_ascii_case("Thermal Salve")
                                && let Some(ref sink) = base_options.log
                            {
                                sink.write(
                                    "decision",
                                    "salve",
                                    json!({
                                        "goal_id": win.goal_id,
                                        "type": type_name,
                                        "reason": win.reason,
                                    }),
                                );
                            }
                        }
                        ShipCommand::EscapeCast => {
                            sync_recent_escape_points(&mut state);
                            let _ = state.save(&state_path);
                        }
                        ShipCommand::ExecuteStep { step, .. } if step.repeats() => {
                            let system = world.snap.solar_system_id;
                            book_round(&mut state, &win.goal_id, Ok(&found), started_ms, system, base_options);
                            status.last_event = Some(format!("round_done: {}", win.goal_id));
                            let _ = state.save(&state_path);
                        }
                        ShipCommand::CastToPoint { .. }
                        | ShipCommand::ExecuteStep { .. }
                        | ShipCommand::Refuel { .. } => {
                            mark_one_shot_goal_completed(&mut state.goals, &win.goal_id);
                        }
                        _ => {}
                    }
                }
                Err(err) => {
                    let err_text = format!("{err:#}");
                    if matches!(win.command, ShipCommand::EscapeCast) {
                        escape.note_cast_failed(world.now_ms);
                    }
                    // An aimed gun that cannot fire now will not before the escape ends.
                    if matches!(win.command, ShipCommand::EngageTarget { .. }) && world.fitted_weapon_aimed {
                        escape.gun_out = true;
                    }
                    let removed_from_manifest = err_text.contains("removed from stack manifest");
                    if removed_from_manifest {
                        state.goals.retain(|g| g.id != win.goal_id);
                        goal_failures.remove(&win.goal_id);
                        let _ = state.save(&state_path);
                        status.last_event =
                            Some(format!("goal_removed: {}", win.goal_id));
                        if let Some(ref sink) = base_options.log {
                            sink.write(
                                "decision",
                                "goal_removed",
                                json!({"goal_id": win.goal_id, "reason": "removed from stack manifest"}),
                            );
                        }
                    }
                    let interrupted_by_control = removed_from_manifest
                        || stop_requested(&config.control_file).is_some()
                        || swap_requested(&config.control_file).is_some()
                        || park_requested(&config.control_file).is_some();
                    if !interrupted_by_control
                        && !win.goal_id.starts_with("P0:")
                        && !win.goal_id.starts_with("P1:")
                    {
                        let before = goal_failures.remove(&win.goal_id);
                        let count = before.as_ref().map_or(1, |last| last.attempts + 1);
                        let failure = GoalFailure {
                            attempts: count,
                            started_ms,
                            error: err_text.clone(),
                            changes: signals.changes.load(Ordering::Acquire),
                            position: world.snap.position,
                        };
                        let repeats = before.is_some_and(|last| failure.repeats(&last));
                        goal_failures.insert(win.goal_id.clone(), failure);
                        let is_bingo_fuel = err_text.contains("bingo_fuel:");
                        let fatal_params = err_text.contains("invalid_params")
                            || err_text.contains("-32602")
                            || err_text.contains("refuel loaded 0 kg across")
                            || err_text.contains("cast destination unreachable")
                            || err_text.contains("cast split refused")
                            || err_text.contains("cast quote refused")
                            || err_text.contains("no harvestable")
                            || err_text.contains(NO_TARGET)
                            || err_text.contains(CAUGHT_BY_OTHERS)
                            || err_text.contains(LEFT_BEHIND)
                            || is_bingo_fuel;
                        let displaced_by_escape_cast = err_text.contains("CastToColdSpace")
                            || err_text.contains("CastToShade")
                            || err_text.contains("CastAway");
                        if let Some(ref sink) = base_options.log {
                            sink.write(
                                "decision",
                                "goal_error",
                                json!({
                                    "goal_id": win.goal_id,
                                    "attempt": count,
                                    "error": err_text,
                                }),
                            );
                        }
                        let gives_up = fatal_params
                            || displaced_by_escape_cast
                            || repeats
                            || count >= MAX_GOAL_CONSECUTIVE_FAILURES;
                        let system = world.snap.solar_system_id;
                        let comes_back = gives_up
                            && book_round(&mut state, &win.goal_id, Err(&err_text), started_ms, system, base_options);
                        if gives_up {
                            let what = if comes_back { "round_ended_early" } else { "goal_failed" };
                            status.last_event = Some(format!("{what}: {}: {err_text}", win.goal_id));
                            goal_failures.remove(&win.goal_id);
                            if !comes_back
                                && let Some(pos) = state.goals.iter().position(|g| g.id == win.goal_id)
                            {
                                let dropped = state.goals.remove(pos);
                                if let Some(sha) = dropped.mission_sha256 {
                                    state
                                        .completed_missions
                                        .insert(format!("{}:{sha}", dropped.id));
                                }
                            }
                            let _ = state.save(&state_path);
                        }
                        if gives_up && !state.goals.iter().any(|g| g.id == win.goal_id && g.comes_home()) {
                            let payload = json!({
                                "goal_id": win.goal_id,
                                "attempts": count,
                                "fatal_invalid_params": fatal_params,
                                "displaced_by_escape_cast": displaced_by_escape_cast,
                                "same_failure_again": repeats,
                                "error": err_text,
                            });
                            if !comes_back {
                                if let Some(ref sink) = base_options.log {
                                    sink.write("decision", "goal_failed", payload.clone());
                                }
                                dispatch_hooks(&config.hooks, "goal_failed", &payload);
                            }
                            if is_bingo_fuel {
                                dispatch_hooks(&config.hooks, "bingo_fuel", &payload);
                                if live_overlay.fuel.uses_route_home()
                                    && !state.goals.iter().any(|g| g.id == "bingo-home")
                                {
                                    let steps = vec![crate::step::MissionStep {
                                        step: Step::GoHome {
                                            system_id: None,
                                            system_name: None,
                                            point: None,
                                            refuel: true,
                                            shade: true,
                                        },
                                        note: Some("route-aware bingo-fuel return home".into()),
                                        risk: crate::step::RiskOverrides::default(),
                                    }];
                                    if let Some(home_goal) =
                                        mission_to_active_goal("bingo-home", 1, "route", &steps)
                                    {
                                        state.goals.push(home_goal);
                                        state.goals.sort_by_key(|g| g.priority);
                                        let _ = state.save(&state_path);
                                        status.last_event =
                                            Some("bingo_home_queued: route".into());
                                        if let Some(ref sink) = base_options.log {
                                            sink.write(
                                                "decision",
                                                "bingo_home_queued",
                                                json!({
                                                    "triggered_by_goal": win.goal_id,
                                                    "mode": "route",
                                                    "home_system_id": live_overlay.fuel.home_system_id,
                                                    "home_system_name": live_overlay.fuel.home_system_name,
                                                    "home_point": live_overlay.fuel.home_point,
                                                    "error": err_text,
                                                }),
                                            );
                                        }
                                    }
                                } else if let Some(ref home_path) = live_overlay.fuel.home_mission
                                    && !state.goals.iter().any(|g| g.id == "bingo-home")
                                {
                                    match crate::mission::parse_mission_doc_file(
                                        Path::new(home_path),
                                        &BTreeMap::new(),
                                    ) {
                                        Ok(doc) => {
                                            let sha = mission_sha256(&doc).unwrap_or_default();
                                            if let Some(home_goal) = mission_to_active_goal(
                                                "bingo-home",
                                                1,
                                                &sha,
                                                &doc.steps,
                                            ) {
                                                state.goals.push(home_goal);
                                                state.goals.sort_by_key(|g| g.priority);
                                                let _ = state.save(&state_path);
                                                status.last_event = Some(format!(
                                                    "bingo_home_queued: {home_path}"
                                                ));
                                                if let Some(ref sink) = base_options.log {
                                                    sink.write(
                                                        "decision",
                                                        "bingo_home_queued",
                                                        json!({
                                                            "triggered_by_goal": win.goal_id,
                                                            "home_mission": home_path,
                                                            "error": err_text,
                                                        }),
                                                    );
                                                }
                                            }
                                        }
                                        Err(home_err) => {
                                            if let Some(ref sink) = base_options.log {
                                                sink.write(
                                                    "decision",
                                                    "bingo_home_error",
                                                    json!({
                                                        "home_mission": home_path,
                                                        "error": format!("{home_err:#}"),
                                                    }),
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                            if !world.snap.is_shaded(limits.sunlit_k) {
                                seek_shade_after_failure =
                                    Some(format!("post-failure shade seek ({})", win.goal_id));
                            }
                        }
                    }
                }
            }

            if win.non_idempotent_op.is_some() {
                state.pending_intent = None;
                let _ = state.save(&state_path);
            }
        }

        // While nothing is under way, other programs may act on the ship.
        under_way |= escape.active && !world.is_held_still();
        under_way |= leap_leg.is_some() || want_ship(&state.goals, world.snap.solar_system_id).next().is_some();
        if !under_way && client.holds_lease() {
            flown = flown && (world.ws.leaping || flight_end(client).await.is_none());
            if !flown {
                let _ = client.release().await;
            }
        }

        write_daemon_status(&config.status_file, &status);

        // Wait up to tick_interval (default 1 s) or wake in <1 ms on urgent Pipe 1 events.
        let tick_ends = tick_started + config.tick_interval;
        let flees = leap_leg.as_ref().is_some_and(|leap| leap.goal_id == "P0:safety");
        leap_leg = wait_for_tick(tick_ends, leap_leg, &signals, client, base_options).await;
        escape.has_fled |= flees && leap_leg.is_none();
    }
}

/// Waits for the next event, at most until `tick_ends`. A Leap under way gets its looks on time
/// meanwhile, and the wait ends when it is over.
async fn wait_for_tick(
    tick_ends: Instant,
    mut leap_leg: Option<LeapUnderWay>,
    signals: &EventSignals,
    client: &mut impl GhostClient,
    options: &RunOptions,
) -> Option<LeapUnderWay> {
    loop {
        let due = leap_leg.as_ref().map_or(tick_ends, |leap| leap.due.min(tick_ends));
        let woken = signals.wait_or_timeout(due - Instant::now()).await;
        if woken || Instant::now() >= tick_ends {
            return leap_leg;
        }
        leap_leg = Some(leap_leg?.look(client, options).await?);
    }
}

/// A Leap the daemon is flying.
struct LeapUnderWay {
    /// The goal it belongs to.
    goal_id: String,
    leg: LeapLeg,
    /// When the leg wants its next look.
    due: Instant,
}

impl LeapUnderWay {
    /// Engages or releases the Leap when a look is due. `None` once the leg is over.
    async fn look(mut self, client: &mut impl GhostClient, options: &RunOptions) -> Option<Self> {
        if Instant::now() < self.due {
            return Some(self);
        }
        match self.leg.look(client).await {
            Ok(LegState::Flying(wait) | LegState::Coasting(wait)) => {
                self.due = Instant::now() + wait;
                Some(self)
            }
            ended => {
                log_leap_refusal(options, &ended);
                self.leg.release(client).await;
                None
            }
        }
    }
}

fn log_leap_refusal(options: &RunOptions, outcome: &Result<LegState>) {
    if let (Some(sink), Ok(LegState::Refused(err))) = (&options.log, outcome) {
        sink.write(
            "decision",
            "leap_activate_error",
            json!({"error": format!("{err:#}")}),
        );
    }
}

/// Logs an order before it goes out, with the step of the goal it belongs to.
pub(crate) fn log_order(goals: &[ActiveGoal], order: &CommandProposal, options: &RunOptions) {
    let Some(sink) = &options.log else { return };
    let goal = goals.iter().find(|goal| goal.id == order.goal_id);
    let (step, steps) = goal
        .and_then(|goal| match &goal.goal {
            GoalKind::Sequence { steps, cursor } => Some((cursor + 1, steps.len())),
            _ => None,
        })
        .unzip();
    sink.write(
        "decision",
        "arbiter",
        json!({
            "priority": order.priority,
            "goal_id": order.goal_id,
            "resource": order.resource,
            "reason": order.reason,
            "step": step,
            "steps": steps,
        }),
    );
}

/// Lets the steps go by what the overlay says now.
fn take_overlay(options: &mut RunOptions, overlay: &LocalOverlay, limits: &SafetyLimits) {
    options.limits = limits.clone();
    options.avoid_zones = overlay.avoid_zones.clone();
    options.fuel_policy = overlay.fuel.clone();
    options.creches = overlay.creches.clone();
}

/// Carries out an order. The answer is the game's, or what a step has found.
pub(crate) async fn execute_arbiter_command(
    client: &mut impl GhostClient,
    world: &ArbiterWorld,
    cmd: &ShipCommand,
    mut baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<Value> {
    match cmd {
        ShipCommand::Stop => client.call("stop", json!({})).await,
        ShipCommand::SetShipPower { powered } => client.call("set_ship_power", json!({"on": powered})).await,
        ShipCommand::CastAbort => client.call("cast_abort", json!({})).await,
        ShipCommand::CancelDocking => client.call("cancel_docking", json!({})).await,
        ShipCommand::UseConsumable { type_name } => {
            let item_id = find_cargo_item(client, type_name)
                .await?
                .with_context(|| format!("consumable \"{type_name}\" not found in cargo"))?;
            client.call("use_item", json!({"item_id": item_id})).await
        }
        // The daemon loop flies the Leap itself (`LeapLeg`) once this has the ship turning.
        ShipCommand::FlyToPoint {
            point,
            distance,
            go_around,
            ..
        } => {
            if let Some(here) = world.snap.position {
                ensure_within_travel(norm(sub(*point, here)))?;
            }
            // Escapes and the way home fly wherever they have to.
            if options.active_goal_id.is_some() {
                options.check_destination(world.snap.solar_system_id, *point)?;
            }
            let flight = json!({
                "ball_id": 0,
                "x": point[0],
                "y": point[1],
                "z": point[2],
                "distance": distance,
                "go_around": go_around,
            });
            order_flight(client, flight).await
        }
        ShipCommand::DeactivateLeap => match &world.fitted_leap_id {
            Some(id) => client.call("deactivate_module", json!({"module_id": id})).await,
            None => Ok(Value::Null),
        },
        ShipCommand::CastToPoint { point } => {
            let here = world.snap.position.unwrap_or([0.0; 3]);
            let dist = norm(sub(*point, here));
            Box::pin(crate::runner::execute_cast_escape_sequence(
                client,
                json!({
                    "target_id": 0,
                    "x": point[0],
                    "y": point[1],
                    "z": point[2],
                    "distance": dist,
                    "align": true,
                }),
                "arbiter_cast_to_point",
                options,
            ))
            .await
            .map(|()| Value::Null)
        }
        ShipCommand::EscapeCast => {
            let label = Box::pin(cast_away(client, &world.ws, options)).await?;
            let _ = client.call("stop", json!({})).await;
            if let Some(ref sink) = options.log {
                sink.write("decision", "escape_cast", json!({"action": label}));
            }
            Ok(label.into())
        }
        ShipCommand::StartCraft {
            machine_key,
            recipe_id,
            runs,
            keep,
        } => {
            let slot = world
                .find_printer(machine_key)
                .with_context(|| format!("printer slot \"{machine_key}\" not found"))?;
            start_job(client, &slot.module_id, *recipe_id, Some(u64::from(*runs)), keep).await
        }
        ShipCommand::CollectCraft { machine_key, fit, .. } => {
            let slot = world
                .find_printer(machine_key)
                .with_context(|| format!("printer slot \"{machine_key}\" not found"))?;
            let collected = match client.call("collect_output", json!({"module_id": slot.module_id})).await {
                Err(err) if is_no_active_job_error(&err.to_string()) => return Ok(Value::Null),
                collected => collected?,
            };
            if *fit {
                fit_collected(client, &collected).await;
            }
            Ok(collected)
        }
        ShipCommand::StartMining { target_ball_id } => {
            let mid = world
                .fitted_miner_id
                .as_ref()
                .context("no fitted mining module")?;
            client.call("start_mining", json!({"module_id": mid, "ball_id": target_ball_id})).await
        }
        ShipCommand::StopMining => match &world.fitted_miner_id {
            Some(id) => client.call("stop_mining", json!({"module_id": id})).await,
            None => Ok(Value::Null),
        },
        ShipCommand::EngageTarget {
            target_ball_id,
            weapon_module_id,
        } if world.fitted_weapon_aimed => shoot_back(client, weapon_module_id, target_ball_id, options).await,
        ShipCommand::EngageTarget {
            target_ball_id,
            weapon_module_id,
        } => {
            let _ = client
                .call("lock_target", json!({"ball_id": target_ball_id}))
                .await;
            let _ = client
                .call("select_target", json!({"ball_id": target_ball_id}))
                .await;
            client.call("activate_module", json!({"module_id": weapon_module_id})).await
        }
        ShipCommand::Undock => undock(client, options).await,
        ShipCommand::Refuel {
            amount,
            fuel_type,
            to_kg,
        } => {
            let step = Step::Refuel {
                amount: *amount,
                fuel_type: fuel_type.clone(),
                floor_kg: None,
                to_kg: *to_kg,
            };
            Box::pin(execute_step_with_guard_resume(
                client,
                0,
                &step,
                &mut baseline_hull_damage,
                options,
            ))
            .await
            .map(|flown| flown.detail)
        }
        ShipCommand::JumpGate {
            target_ball_id,
            gate_to,
        } => {
            let step = Step::Jump {
                target: target_ball_id.clone().map(Target::ByBallId),
                gate_to: gate_to.clone(),
            };
            Box::pin(execute_step_with_guard_resume(
                client,
                0,
                &step,
                &mut baseline_hull_damage,
                options,
            ))
            .await
            .map(|flown| flown.detail)
        }
        ShipCommand::ExecuteStep { step, parked_ok, known_wrecks } => {
            let mut step_opts = RunOptions { known_wrecks: known_wrecks.clone(), ..options.clone() };
            if let Some(limit) = parked_ok {
                step_opts.limits.parked_ok = true;
                step_opts.limits.parked_ok_limit = Some(*limit);
            }
            Box::pin(execute_step_with_guard_resume(
                client,
                0,
                step,
                &mut baseline_hull_damage,
                &step_opts,
            ))
            .await
            .map(|flown| flown.detail)
        }
    }
}

fn record_recent_contact_pos(entries: &mut Vec<(Vec3, Instant)>, pos: Vec3, now: Instant) {
    if !pos.iter().all(|c| c.is_finite()) {
        return;
    }
    if let Some((_, ts)) = entries.iter_mut().find(|(p, _)| norm(sub(*p, pos)) < 5_000.0) {
        *ts = now;
        return;
    }
    entries.push((pos, now));
    if entries.len() > 32 {
        entries.remove(0);
    }
}

fn record_recent_escape_occluder(
    entries: &mut Vec<(String, Instant)>,
    occluder_id: String,
    now: Instant,
) {
    if occluder_id.is_empty() {
        return;
    }
    if let Some((_, ts)) = entries.iter_mut().find(|(id, _)| *id == occluder_id) {
        *ts = now;
        return;
    }
    entries.push((occluder_id, now));
    if entries.len() > 16 {
        entries.remove(0);
    }
}

fn sync_recent_escape_points(state: &mut ArbiterState) {
    let mut pts = recent_escape_points();
    if pts.len() > 8 {
        let drop_n = pts.len() - 8;
        pts.drain(0..drop_n);
    }
    state.recent_escape_points = pts;
}

/// The goals that want the ship now, the most urgent one first.
fn want_ship(goals: &[ActiveGoal], solar_system_id: u64) -> impl Iterator<Item = &ActiveGoal> {
    goals.iter().filter(move |goal| !goal.background && goal.rests_until(Some(solar_system_id)).is_none())
}

fn active_step_parked_ok(goals: &[ActiveGoal], solar_system_id: u64) -> Option<usize> {
    want_ship(goals, solar_system_id).find_map(|goal| match current_step(&goal.goal)? {
        GoalKind::DelegatedStep { parked_ok, .. } => *parked_ok,
        _ => None,
    })
}

/// The step that a goal is at.
pub(crate) fn current_step(goal: &GoalKind) -> Option<&GoalKind> {
    match goal {
        GoalKind::Sequence { steps, cursor } => steps.get(*cursor).and_then(current_step),
        step => Some(step),
    }
}

fn current_step_mut(goal: &mut GoalKind) -> Option<&mut GoalKind> {
    match goal {
        GoalKind::Sequence { steps, cursor } => steps.get_mut(*cursor).and_then(current_step_mut),
        step => Some(step),
    }
}

/// Whether the step of the first goal that wants the ship keeps it inside a structure.
fn is_indoors(goals: &[ActiveGoal], solar_system_id: u64) -> bool {
    let step = want_ship(goals, solar_system_id).next().and_then(|goal| current_step(&goal.goal));
    matches!(step, Some(GoalKind::DelegatedStep { step, .. }) if step.is_indoors())
}

/// Whether the step that a goal is at can be done in one place only, without looking who is there.
fn goes_to_a_place(goal: &GoalKind) -> bool {
    let step = current_step(goal);
    let to = |step: &GoalKind| {
        matches!(step, GoalKind::FlyToPoint { .. } | GoalKind::JumpGate { .. } | GoalKind::HarvestQuota { .. })
    };
    step.is_some_and(to)
}

/// Whether the step that a goal is at takes the ship on from wherever an escape has left it.
fn flies_on(goal: &GoalKind) -> bool {
    let stays = |step: &GoalKind| {
        matches!(step, GoalKind::CraftOrder { .. } | GoalKind::FinishOrders | GoalKind::WaitUntil { .. })
    };
    !goes_to_a_place(goal) && current_step(goal).is_some_and(|step| !stays(step))
}

fn goal_pending_harvest_info(goal: &GoalKind) -> Option<(String, f64)> {
    match goal {
        GoalKind::DelegatedStep { step, .. } => match step.as_ref() {
            Step::Harvest {
                kind,
                search_range_m,
                ..
            } => Some((
                kind.clone(),
                search_range_m.unwrap_or(crate::exec::harvest::DEFAULT_HARVEST_SEARCH_RANGE_M),
            )),
            _ => None,
        },
        GoalKind::Sequence { steps, cursor } => {
            steps.get(*cursor).and_then(goal_pending_harvest_info)
        }
        _ => None,
    }
}

fn pending_foreground_harvest_info(goals: &[ActiveGoal]) -> Option<(String, f64)> {
    goals
        .iter()
        .filter(|g| !g.background)
        .find_map(|g| goal_pending_harvest_info(&g.goal))
}

fn goal_contains_craft(kind: &GoalKind) -> bool {
    match kind {
        GoalKind::CraftOrder { .. } | GoalKind::FinishOrders => true,
        GoalKind::Sequence { steps, .. } => steps.iter().any(goal_contains_craft),
        _ => false,
    }
}

fn goal_contains_harvest(kind: &GoalKind) -> bool {
    match kind {
        GoalKind::HarvestQuota { .. } => true,
        GoalKind::Sequence { steps, .. } => steps.iter().any(goal_contains_harvest),
        _ => false,
    }
}

/// The craft order that a goal is working on now, if any.
fn craft_order(goal: &mut ActiveGoal) -> Option<&mut GoalKind> {
    current_step_mut(&mut goal.goal).filter(|step| matches!(step, GoalKind::CraftOrder { .. }))
}

/// Books a round that is over and comes back. It ended with what it found, or early because of an error. From one that
/// ended early the ship comes home first, and that is booked in the same way. Returns whether the goal is such a round.
fn book_round(
    state: &mut ArbiterState,
    goal_id: &str,
    end: Result<&Value, &str>,
    started_ms: u64,
    solar_system_id: u64,
    options: &RunOptions,
) -> bool {
    let goal = state.goals.iter_mut().find(|goal| goal.id == goal_id && goal.repeats());
    let step = goal.and_then(|goal| current_step_mut(&mut goal.goal));
    let Some(GoalKind::DelegatedStep { step, next, .. }) = step else { return false };
    let so_far = options.round_so_far.end(Some(goal_id));
    let mut last = next.take();
    let ended_early = last.as_mut().and_then(|last| last.ended_early.take());
    let was_way_home = ended_early.is_some();
    let mut found = ended_early.or(end.ok().cloned()).unwrap_or(so_far);
    let mut after = match last {
        Some(booked) if was_way_home => booked,
        last => NextRound::after(&found, started_ms, solar_system_id, last),
    };
    if let Err(why) = end {
        let mut errors = found["errors"].as_array().cloned().unwrap_or_default();
        errors.push(json!(why));
        found["errors"] = json!(errors);
    }
    if was_way_home || end.is_err() {
        found["returned"] = json!(was_way_home && end.is_ok());
    }
    if end.is_err() && !was_way_home && step.way_home().is_some() {
        after.ended_early = Some(found);
    } else if let Some(sink) = &options.log {
        let next_in_s = after.due_ms.saturating_sub(now_ms()) / 1_000;
        sink.write("decision", "round_done", json!({"goal_id": goal_id, "next_in_s": next_in_s, "found": found}));
    }
    *next = Some(after);
    true
}

/// The stack file, and what it said when the goals were last set by it.
#[derive(Default)]
pub(crate) struct StackWatch {
    path: std::path::PathBuf,
    taken_up: Option<String>,
    /// Whether a goal was left as it was then, because a step of it was under way.
    is_partial: bool,
}

impl StackWatch {
    /// Sets the goals by the stack file when it has changed: those that are gone from it or whose mission is another
    /// one now go, and the new ones come. A finished mission stays finished for as long as the file lists it. The goal
    /// `flying` has a step under way, and changes only after that. Returns whether the file has changed.
    pub(crate) fn follow(
        &mut self,
        state: &mut ArbiterState,
        state_path: &Path,
        failures: &mut HashMap<String, GoalFailure>,
        status: &mut DaemonStatus,
        flying: Option<&str>,
        options: &RunOptions,
    ) -> bool {
        let Ok(raw) = std::fs::read_to_string(&self.path) else { return false };
        let is_known = self.taken_up.as_ref() == Some(&raw);
        if is_known && (flying.is_some() || !self.is_partial) {
            return false;
        }
        (self.taken_up, self.is_partial) = (Some(raw), flying.is_some());
        let tell = |what: &str, payload: Value| {
            if let Some(sink) = &options.log {
                sink.write("decision", what, payload);
            }
        };
        let loaded = match load_stacked_missions_from_file(&self.path) {
            Ok(loaded) => loaded,
            Err(err) => {
                status.last_event = Some(format!("stack_reload_error: {err:#}"));
                tell("stack_error", json!({"path": self.path, "error": format!("{err:#}")}));
                return true;
            }
        };
        let listed: HashMap<String, String> =
            loaded.iter().filter_map(|sm| Some((sm.id.clone(), mission_sha256(&sm.mission).ok()?))).collect();
        let before = state.clone();
        state.goals.retain(|goal| {
            let sha = listed.get(&goal.id);
            let stays = goal.id == "bingo-home" || flying == Some(&goal.id);
            if stays || (sha.is_some() && sha == goal.mission_sha256.as_ref()) {
                return true;
            }
            let reason = if sha.is_some() { "mission changed in stack manifest" } else { "removed from stack manifest" };
            tell("goal_removed", json!({"goal_id": goal.id, "reason": reason}));
            false
        });
        failures.retain(|id, _| state.goals.iter().any(|goal| goal.id == *id));
        // A mission that leaves the file and comes back runs again.
        state.completed_missions.retain(|key| listed.iter().any(|(id, sha)| *key == format!("{id}:{sha}")));
        for sm in loaded {
            let Some(sha) = listed.get(&sm.id) else { continue };
            let key = format!("{}:{sha}", sm.id);
            if state.completed_missions.contains(&key) {
                status.last_event = Some(format!("stack_skipped_completed: {}", sm.id));
                tell("stack_skipped", json!({"goal_id": sm.id, "reason": "already_completed", "key": key}));
            } else if !state.goals.iter().any(|goal| goal.id == sm.id) {
                let priority = sm.priority.min(u8::MAX as u32) as u8;
                state.goals.extend(mission_to_active_goal(&sm.id, priority, sha, &sm.mission.steps));
            }
        }
        if *state != before {
            state.goals.sort_by_key(|goal| goal.priority);
            let _ = state.save(state_path);
        }
        true
    }
}

/// Takes a finished goal off the list and remembers its mission, so that the stack file does not bring it back.
/// Returns what the hooks are told.
pub(crate) fn retire(state: &mut ArbiterState, idx: usize, status: &mut DaemonStatus, options: &RunOptions) -> Value {
    let done = state.goals.remove(idx);
    if let Some(sha) = done.mission_sha256 {
        state.completed_missions.insert(format!("{}:{sha}", done.id));
    }
    status.stack_runs += 1;
    status.last_event = Some(format!("goal_done: {}", done.id));
    if let Some(sink) = &options.log {
        sink.write("decision", "mission_done", json!({"goal_id": done.id}));
    }
    json!({"goal_id": done.id, "priority": done.priority})
}

/// Books a job that was started, or whose output was collected. The batch counts for the goal that started it,
/// whoever collects it.
pub(crate) fn book_craft(
    state: &mut ArbiterState,
    slots: &mut HashMap<String, IndustrySlot>,
    order: &CommandProposal,
    options: &RunOptions,
) {
    let goal_id = &order.goal_id;
    let module_of = |key: &str| find_slot(slots, key).map(|slot| slot.module_id.clone());
    let (module, now_is, what, told) = match &order.command {
        ShipCommand::StartCraft { machine_key, recipe_id, runs, .. } => {
            state.active_jobs.insert(machine_key.clone(), *recipe_id);
            let goal = state.goals.iter_mut().find(|goal| goal.id == *goal_id);
            if let Some(GoalKind::CraftOrder { batch_started, .. }) = goal.and_then(craft_order) {
                *batch_started = true;
            }
            let told = json!({"goal_id": goal_id, "machine": machine_key, "recipe_id": recipe_id, "runs": runs});
            (module_of(machine_key), IndustryJobState::Running, "craft_started", told)
        }
        ShipCommand::CollectCraft { machine_key, recipe_id, .. } => {
            state.active_jobs.remove(machine_key);
            let module = module_of(machine_key);
            for wanted in state.goals.iter_mut().filter_map(craft_order) {
                if let GoalKind::CraftOrder { machine_key, recipe_id: made, batch_started, completed_batches, .. } = wanted
                    && *batch_started
                    && made == recipe_id
                    && module_of(machine_key) == module
                {
                    *batch_started = false;
                    *completed_batches = completed_batches.saturating_add(1);
                    break;
                }
            }
            let told = json!({"goal_id": goal_id, "machine": machine_key, "recipe_id": recipe_id});
            (module, IndustryJobState::Idle, "crafted", told)
        }
        _ => return,
    };
    for slot in slots.values_mut().filter(|slot| Some(&slot.module_id) == module.as_ref()) {
        slot.state = now_is.clone();
    }
    if let Some(sink) = &options.log {
        sink.write("decision", what, told);
    }
}

fn mark_one_shot_goal_completed(goals: &mut [ActiveGoal], goal_id: &str) {
    for goal in goals.iter_mut().filter(|goal| goal.id == goal_id) {
        if let Some(
            GoalKind::UseItem { completed, .. }
            | GoalKind::CastToPoint { completed, .. }
            | GoalKind::DelegatedStep { completed, .. }
            | GoalKind::Refuel { completed, .. },
        ) = current_step_mut(&mut goal.goal)
        {
            *completed = true;
        }
    }
}

pub(crate) fn parse_industry_slots(ind: &Value) -> HashMap<String, IndustrySlot> {
    let mut map = HashMap::new();
    for m in ind["modules"].as_array().into_iter().flatten() {
        let Some(mid) = m.get("module_id").filter(|v| !v.is_null()).cloned() else {
            continue;
        };
        let type_name = m["name"].as_str().unwrap_or("Printer").to_owned();
        let state = match m["job"]["state"].as_str().unwrap_or("idle") {
            "ready" | "complete" | "done" => IndustryJobState::Ready,
            "running" | "active" | "in_progress" => IndustryJobState::Running,
            _ => IndustryJobState::Idle,
        };
        let slot = IndustrySlot {
            module_id: mid.clone(),
            type_name: type_name.clone(),
            state,
            recipe_id: m["job"]["recipe_id"].as_u64(),
        };
        let type_key = format!("type:{}", type_name.to_ascii_lowercase());
        map.insert(type_key, slot.clone());
        if let Some(id_str) = mid
            .as_u64()
            .map(|n| n.to_string())
            .or_else(|| mid.as_str().map(str::to_owned))
        {
            map.insert(format!("id:{id_str}"), slot);
        }
    }
    map
}

// Re-export parse_vec3 reference guard (kept clean if unused).
#[allow(dead_code)]
fn _unused_parse_vec3_check(v: &Value) -> Option<Vec3> {
    parse_vec3(v)
}

#[allow(dead_code)]
fn _unused_speed_const() -> f64 {
    CRAFT_PARKED_SPEED_MPS
}

/// For sessions that have one connection only.
#[cfg(test)]
pub(crate) async fn no_connection() -> Result<gmind_client::MockClient> {
    anyhow::bail!("no other connection")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::daemon::{DAEMON_LEASE_RENEW_S, DEFAULT_DEADMAN_TIMEOUT_S, PluginHook};
    use crate::exec::leap_game::{LeapGame, PRINTER_ID};
    use crate::telemetry::LoggingClient;
    use ghost_world::shapes::{add, normalize, scale};
    use gmind_client::{GameError, MockClient};
    use std::time::Duration;

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "gmind_arbiter_{tag}_{}_{}",
            std::process::id(),
            now_ms()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn arbitrate_allows_concurrent_foreground_flight_and_background_craft_and_resolves_conflicts() {
        let proposals = vec![
            // P2 background craft on Printer A
            CommandProposal {
                priority: 3,
                goal_id: "craft-p2".into(),
                resource: ResourceSlot::Printer {
                    key: "type:emergency printer".into(),
                },
                command: ShipCommand::StartCraft {
                    machine_key: "type:emergency printer".into(),
                    recipe_id: 99,
                    runs: 1,
                    keep: Vec::new(),
                },
                reason: "lower priority craft".into(),
                non_idempotent_op: None,
            },
            // P1 foreground travel on HullMotion
            CommandProposal {
                priority: 2,
                goal_id: "travel-p1".into(),
                resource: ResourceSlot::HullMotion,
                command: ShipCommand::FlyToPoint {
                    point: [50_000.0, 0.0, 0.0],
                    distance: 50.0,
                    go_around: true,
                    activate_leap: false,
                    into_shade: false,
                },
                reason: "foreground travel".into(),
                non_idempotent_op: None,
            },
            // P1 higher-priority craft competing for the SAME Printer A
            CommandProposal {
                priority: 2,
                goal_id: "craft-p1".into(),
                resource: ResourceSlot::Printer {
                    key: "type:emergency printer".into(),
                },
                command: ShipCommand::StartCraft {
                    machine_key: "type:emergency printer".into(),
                    recipe_id: 42,
                    runs: 2,
                    keep: Vec::new(),
                },
                reason: "higher priority craft".into(),
                non_idempotent_op: None,
            },
        ];

        let winners = arbitrate(proposals, &HashSet::new());
        assert_eq!(winners.len(), 2, "HullMotion + Printer run concurrently in one tick");
        assert!(winners.iter().any(|w| w.goal_id == "travel-p1"));
        assert!(winners.iter().any(|w| w.goal_id == "craft-p1"));
        assert!(
            !winners.iter().any(|w| w.goal_id == "craft-p2"),
            "lower-priority printer conflict must lose"
        );
    }

    #[test]
    fn arbitrate_p0_safety_preempts_all_lower_priority_hull_commands() {
        let mut blocked = HashSet::new();
        blocked.insert(ResourceSlot::HullMotion);
        let proposals = vec![
            CommandProposal {
                priority: 2,
                goal_id: "travel-p1".into(),
                resource: ResourceSlot::HullMotion,
                command: ShipCommand::FlyToPoint {
                    point: [99_000.0, 0.0, 0.0],
                    distance: 50.0,
                    go_around: true,
                    activate_leap: false,
                    into_shade: false,
                },
                reason: "mission travel".into(),
                non_idempotent_op: None,
            },
            CommandProposal {
                priority: 0,
                goal_id: "P0:safety".into(),
                resource: ResourceSlot::HullMotion,
                command: ShipCommand::FlyToPoint {
                    point: [5_000.0, 0.0, 0.0],
                    distance: 50.0,
                    go_around: true,
                    activate_leap: false,
                    into_shade: true,
                },
                reason: "escape to shade".into(),
                non_idempotent_op: None,
            },
        ];
        let winners = arbitrate(proposals, &blocked);
        assert_eq!(winners.len(), 1);
        assert_eq!(winners[0].goal_id, "P0:safety");
    }

    #[test]
    fn arbiter_state_round_trips_level_triggered_goals_and_pending_intent() {
        let dir = temp_dir("state");
        let path = dir.join("daemon_state.json");
        let mut st = ArbiterState::default();
        st.goals.push(ActiveGoal {
            id: "salves".into(),
            priority: 2,
            mission_sha256: Some("abc123".into()),
            background: true,
            goal: GoalKind::CraftOrder {
                machine_key: "type:emergency printer".into(),
                recipe_id: 77,
                runs: 2,
                keep: vec!["Platinoids".into()],
                target_batches: 3,
                completed_batches: 1,
                batch_started: true,
                fit: false,
            },
        });
        st.delivered.insert("ore".into(), 400);
        st.pending_intent = Some(PendingIntent {
            goal_id: "salves".into(),
            op: "start_job:type:emergency printer:77".into(),
            started_ms: 9999,
        });
        st.save(&path).unwrap();

        let loaded = ArbiterState::load(&path).unwrap();
        assert_eq!(loaded.goals.len(), 1);
        assert_eq!(loaded.delivered.get("ore"), Some(&400));
        assert_eq!(loaded.pending_intent, st.pending_intent);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn arbiter_daemon_runs_foreground_travel_and_background_craft_concurrently_and_preempts_on_pipe1_hit()
    {
        let dir = temp_dir("concurrent");
        let stack_path = dir.join("stack.toml");
        let travel_path = dir.join("travel.json");
        let craft_path = dir.join("craft.json");
        std::fs::write(
            &travel_path,
            r#"[{"do": "travel", "point": [50000.0, 0.0, 0.0], "gap": 50.0}]"#,
        )
        .unwrap();
        std::fs::write(
            &craft_path,
            r#"[{"do": "craft", "module": "Emergency Printer", "recipe_id": 77, "runs": 1}]"#,
        )
        .unwrap();
        crate::stack::save_stack_file(
            &stack_path,
            &crate::stack::StackFile {
                format: 1,
                missions: vec![
                    crate::stack::StackFileEntry {
                        id: "fg-travel".into(),
                        priority: 1,
                        path: travel_path.display().to_string(),
                        params: BTreeMap::new(),
                    },
                    crate::stack::StackFileEntry {
                        id: "bg-craft".into(),
                        priority: 2,
                        path: craft_path.display().to_string(),
                        params: BTreeMap::new(),
                    },
                ],
            },
        )
        .unwrap();

        let mut client = MockClient::new();
        client.set_default(
            "get_ship_state",
            json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
        );
        client.set_default(
            "get_temperature",
            json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
        );
        client.set_default(
            "get_shell_status",
            json!({"shell_points": 2.0, "shell_points_cap": 100.0}),
        );
        client.set_default(
            "get_vitals",
            json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
        );
        client.set_default("list_ships", json!({"ships": []}));
        client.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
        client.set_default("get_flight_input", json!({"guided": {"flight": null}}));
        client.set_default("get_cast_status", json!({"plotted": false}));
        client.set_default("list_abilities", json!({"ship_powered": true, "abilities": []}));
        client.set_default("list_modules", json!({"modules": []}));
        client.set_default("list_cargo", json!({"items": []}));
        client.set_default(
            "list_landmarks",
            json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}),
        );
        client.set_default(
            "list_nearby",
            json!({"objects": [{"ball_id": "ast-1", "category_name": "Asteroid", "type_name": "Silicate", "distance": 1_500.0}]}),
        );
        client.set_default(
            "get_direction",
            json!({"direction": [1.0, 0.0, 0.0], "centre_distance": 1_700.0, "distance": 1_500.0}),
        );
        client.set_default("get_collision_shapes", json!({"shapes": []}));
        client.push_reply(
            "list_industry",
            json!({"modules": [{"module_id": 11, "name": "Emergency Printer", "job": {"state": "idle"}}]}),
        );
        client.set_default(
            "list_industry",
            json!({"modules": [{"module_id": 11, "name": "Emergency Printer", "job": {"state": "ready"}}]}),
        );
        client.set_default("fly_to", json!({"ok": true}));
        client.set_default("start_job", json!({"ok": true}));
        client.set_default("collect_output", json!({"ok": true}));
        client.set_default("stop", json!({"ok": true}));

        let cfg = DaemonConfig {
            stack_file: stack_path,
            control_file: dir.join("daemon.control.json"),
            status_file: dir.join("daemon.status.json"),
            atlas_path: Some(dir.join("atlas.json")),
            overlay_path: None,
            duel_policy_path: None,
            fight_back: false,
            hooks: Vec::new(),
            detour_hook: None,
            render_off: false,
            tick_interval: Duration::ZERO,
            max_ticks: 2,
        };
        let signals = EventSignals::new();
        let heartbeat = LeaseHeartbeat::new();
        // Tick 1: both fg-travel (`fly_to`) AND bg-craft (`start_job`) fire on the SAME tick!
        // Tick 2: simulate Pipe 1 `industry_job_ready` -> collects craft while continuing travel!
        let rep = run_arbiter_daemon_session(
            &mut client,
            &no_connection,
            &cfg,
            &LocalOverlay::default(),
            &RunOptions {
                external_lease_renewer: true,
                poll_interval: Duration::ZERO,
                ..RunOptions::default()
            },
            0,
            Arc::clone(&signals),
            Arc::clone(&heartbeat),
        )
        .await
        .unwrap();
        assert_eq!(rep.ticks, 2);
        assert!(
            client.history().iter().any(|c| c.command == "fly_to"),
            "foreground travel must run"
        );
        assert!(
            client.history().iter().any(|c| c.command == "start_job"),
            "background craft must run concurrently on free Printer slot"
        );

        // Now inject a Pipe 1 manual Cutting Laser hit -> P0 Safety Shield preempts immediately!
        signals.ingest(
            &json!({"event": "game_message", "payload": {"kind": "combat", "text": "95 hits from RaiderLaser"}}),
            None,
        );
        let cfg2 = DaemonConfig { max_ticks: 1, ..cfg };
        let rep2 = run_arbiter_daemon_session(
            &mut client,
            &no_connection,
            &cfg2,
            &LocalOverlay::default(),
            &RunOptions {
                external_lease_renewer: true,
                poll_interval: Duration::ZERO,
                ..RunOptions::default()
            },
            0,
            signals,
            heartbeat,
        )
        .await
        .unwrap();
        assert_eq!(rep2.guard_escapes, 1, "Pipe 1 combat hit must trigger P0 safety escape");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mission_to_active_goal_lifts_all_step_families_without_dropping() {
        let raw = r#"[
            {"do": "refuel", "to_kg": 400.0},
            {"do": "use", "type": "Thermal Salve"},
            {"do": "cast", "point": [1000.0, 0.0, 0.0]},
            {"do": "harvest", "kind": "Grist", "stock": 100.0, "yields": {"Grist Ore": 10.0}},
            {"do": "jump", "gate_to": "SYS-B"},
            {"do": "loot_nearby", "type": "Wreckage"},
            {"do": "install_exterior", "type": "Leap Booster"},
            {"do": "finish_orders"},
            {"do": "wreck_round", "lookouts": [{"point": [0.0, 0.0, 0.0]}]},
            {"do": "dock", "target": "dock-1", "take": true},
            {"do": "route", "point": [1000.0, 0.0, 0.0]}
        ]"#;
        let steps = crate::step::parse_mission_str(raw).unwrap();
        let lifted = mission_to_active_goal("multi", 1, "sha123", &steps).unwrap();
        match lifted.goal {
            GoalKind::Sequence { steps: lifted_steps, .. } => {
                assert_eq!(lifted_steps.len(), 11, "every step family must lift with zero drops");
                assert!(matches!(lifted_steps[0], GoalKind::Refuel { .. }));
                assert!(matches!(lifted_steps[1], GoalKind::UseItem { .. }));
                assert!(matches!(lifted_steps[2], GoalKind::DelegatedStep { .. }));
                assert!(matches!(lifted_steps[3], GoalKind::DelegatedStep { .. }));
                assert!(matches!(lifted_steps[4], GoalKind::JumpGate { .. }));
                assert!(matches!(lifted_steps[5], GoalKind::DelegatedStep { .. }));
                assert!(matches!(lifted_steps[6], GoalKind::DelegatedStep { .. }));
                assert!(matches!(lifted_steps[7], GoalKind::FinishOrders));
                assert!(matches!(lifted_steps[8], GoalKind::DelegatedStep { .. }));
                assert!(matches!(lifted_steps[9], GoalKind::DelegatedStep { .. }));
                assert!(matches!(lifted_steps[10], GoalKind::DelegatedStep { .. }));
            }
            other => panic!("expected Sequence, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn arbiter_swap_waits_for_safe_boundary_then_persists_state_and_exits() {
        let dir = temp_dir("swap");
        let ctrl_path = dir.join("daemon.control.json");
        let status_path = dir.join("daemon.status.json");
        let state_path = dir.join("daemon_state.json");
        crate::daemon::write_swap_request(&ctrl_path, "upgrade to v0.2.0").unwrap();

        let mut client = MockClient::new();
        client.set_default(
            "get_ship_state",
            json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
        );
        // Tick 1: hot sunlit + hostile raider -> P0 escape active -> swap MUST WAIT!
        // Tick 2: safe shaded + no threats -> chain closes -> swap saves state and exits cleanly!
        client.push_reply(
            "get_temperature",
            json!({"external": 650.0, "internal": 460.0, "overheat_at": 500.0}),
        );
        client.set_default(
            "get_temperature",
            json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
        );
        client.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
        client.set_default(
            "get_vitals",
            json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
        );
        client.push_reply(
            "list_ships",
            json!({"ships": [{"ball_id": "r-1", "npc": true, "name": "Raider", "distance": 5_000.0, "attacking_me": true}]}),
        );
        client.set_default("list_ships", json!({"ships": []}));
        client.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
        client.set_default("get_flight_input", json!({"guided": {"flight": null}}));
        client.set_default("get_cast_status", json!({"plotted": false}));
        client.set_default("list_abilities", json!({"ship_powered": true, "abilities": []}));
        client.set_default("list_modules", json!({"modules": []}));
        client.set_default("list_cargo", json!({"items": []}));
        client.set_default("list_landmarks", json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}));
        client.set_default(
            "list_nearby",
            json!({"objects": [{"ball_id": "ast-1", "category_name": "Asteroid", "type_name": "Silicate", "distance": 1_500.0}]}),
        );
        client.set_default(
            "get_direction",
            json!({"direction": [1.0, 0.0, 0.0], "centre_distance": 1_700.0, "distance": 1_500.0}),
        );
        client.set_default("get_collision_shapes", json!({"shapes": []}));
        client.set_default("fly_to", json!({"ok": true}));
        client.set_default("stop", json!({"ok": true}));

        let cfg = DaemonConfig {
            stack_file: dir.join("missing.toml"),
            control_file: ctrl_path.clone(),
            status_file: status_path.clone(),
            atlas_path: Some(dir.join("atlas.json")),
            overlay_path: None,
            duel_policy_path: None,
            fight_back: false,
            hooks: Vec::new(),
            detour_hook: None,
            render_off: false,
            tick_interval: Duration::ZERO,
            max_ticks: 10,
        };
        let rep = run_arbiter_daemon_session(
            &mut client,
            &no_connection,
            &cfg,
            &LocalOverlay::default(),
            &RunOptions {
                external_lease_renewer: true,
                poll_interval: Duration::ZERO,
                ..RunOptions::default()
            },
            0,
            EventSignals::new(),
            LeaseHeartbeat::new(),
        )
        .await
        .unwrap();

        assert!(rep.stopped_cleanly);
        assert!(rep.ticks >= 2, "swap must defer past tick 1 active escape");
        assert!(
            rep.stop_reason.as_deref().is_some_and(|r| r.starts_with("swap:")),
            "{:?}",
            rep.stop_reason
        );
        assert!(!ctrl_path.exists(), "swap control file must be cleared on handoff");
        assert!(state_path.exists(), "daemon_state.json must be flushed before swap exit");
        let st = crate::daemon::read_daemon_status(&status_path).unwrap().unwrap();
        assert_eq!(st.state, "ready_for_swap");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn arbiter_emits_mode_transitions_craft_decisions_beam_overview_and_reloads_overlay() {
        let dir = temp_dir("watch_parity");
        let log_path = dir.join("watch.ndjson");
        let overlay_path = dir.join("overlay.toml");
        let stack_path = dir.join("stack.toml");
        let craft_path = dir.join("craft.json");
        std::fs::write(&overlay_path, "avoid_pilots = []\n").unwrap();
        std::fs::write(
            &craft_path,
            r#"[{"do": "craft", "module": "Emergency Printer", "recipe_id": 77, "runs": 1, "keep": ["Platinoids"]}]"#,
        )
        .unwrap();
        crate::stack::save_stack_file(
            &stack_path,
            &crate::stack::StackFile {
                format: 1,
                missions: vec![crate::stack::StackFileEntry {
                    id: "salves".into(),
                    priority: 2,
                    path: craft_path.display().to_string(),
                    params: BTreeMap::new(),
                }],
            },
        )
        .unwrap();

        let sink = crate::telemetry::LogSink::spawn(&log_path, "gmind-daemon").unwrap();
        let mut raw = MockClient::new();
        raw.set_default(
            "get_ship_state",
            json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
        );
        raw.set_default(
            "get_temperature",
            json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
        );
        raw.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
        raw.set_default(
            "get_vitals",
            json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
        );
        raw.set_default("list_ships", json!({"ships": []}));
        raw.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
        raw.set_default("get_flight_input", json!({"guided": {"flight": null}}));
        raw.set_default("get_cast_status", json!({"plotted": false}));
        raw.set_default("list_abilities", json!({"ship_powered": true, "abilities": []}));
        raw.set_default("get_beam_state", json!({"firing": false}));
        raw.set_default("list_overview", json!({"objects": []}));
        raw.set_default(
            "list_modules",
            json!({"modules": [{"module_id": 55, "type_name": "Cutting Laser"}]}),
        );
        let stacks = crate::exec::craft::tests::stock_up(&mut raw, 77);
        raw.set_default("list_landmarks", json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}));
        raw.set_default("list_nearby", json!({"objects": []}));
        raw.push_reply(
            "list_industry",
            json!({"modules": [{"module_id": 11, "name": "Emergency Printer", "job": {"state": "idle"}}]}),
        );
        raw.set_default(
            "list_industry",
            json!({"modules": [{"module_id": 11, "name": "Emergency Printer", "job": {"state": "ready"}}]}),
        );
        raw.set_default("start_job", json!({"ok": true}));
        raw.set_default("collect_output", json!({"ok": true}));

        let mut logged = crate::telemetry::LoggingClient::new(raw, sink.clone());
        let cfg = DaemonConfig {
            stack_file: stack_path,
            control_file: dir.join("daemon.control.json"),
            status_file: dir.join("daemon.status.json"),
            atlas_path: Some(dir.join("atlas.json")),
            overlay_path: Some(overlay_path),
            duel_policy_path: None,
            fight_back: false,
            hooks: Vec::new(),
            detour_hook: None,
            render_off: false,
            tick_interval: Duration::ZERO,
            max_ticks: 32,
        };
        let signals = EventSignals::new();
        let _rep = run_arbiter_daemon_session(
            &mut logged,
            &no_connection,
            &cfg,
            &LocalOverlay::default(),
            &RunOptions {
                external_lease_renewer: true,
                poll_interval: Duration::ZERO,
                log: Some(sink.clone()),
                ..RunOptions::default()
            },
            0,
            signals,
            LeaseHeartbeat::new(),
        )
        .await
        .unwrap();
        sink.flush();
        drop(logged);
        drop(sink);

        let body = std::fs::read_to_string(&log_path).unwrap();
        assert!(body.contains("\"args\":{\"module_id\":55},\"kind\":\"poll\",\"name\":\"get_beam_state\""), "{body}");
        let job = format!("\"args\":{{\"item_ids\":{stacks},\"module_id\":11,\"recipe_id\":77,\"runs\":1}},\"kind\":\"poll\",\"name\":\"start_job\"");
        assert!(body.contains(&job), "{body}");
        assert!(body.contains("\"args\":{\"module_id\":11},\"kind\":\"poll\",\"name\":\"collect_output\""), "{body}");
        assert!(body.contains("\"name\":\"list_overview\""), "{body}");
        assert!(body.contains("\"from\":\"Rest\",\"to\":\"Mission\""), "{body}");
        assert!(body.contains("\"kind\":\"decision\",\"name\":\"craft_started\""), "{body}");
        assert!(body.contains("\"kind\":\"decision\",\"name\":\"crafted\""), "{body}");

        let state_path = dir.join("daemon_state.json");
        assert!(state_path.exists(), "daemon_state.json must be saved");
        let persisted = ArbiterState::load(&state_path).unwrap();
        assert!(
            persisted.active_jobs.is_empty(),
            "CollectCraft must clear active_jobs in daemon_state.json, found {:?}",
            persisted.active_jobs
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn execute_arbiter_command_sends_valid_ghost_protocol_wire_arguments() {
        let mut client = MockClient::new();
        for cmd in [
            "start_job",
            "collect_output",
            "start_mining",
            "stop_mining",
            "set_ship_power",
            "cast_plot",
            "cast_commit",
        ] {
            client.set_default(cmd, json!({"ok": true}));
        }
        client.push_reply(
            "get_cast_status",
            json!({"arrival": null, "charging": false, "phase": null, "plot": {"aligned": true, "off_rad": 0.001}}),
        );
        client.set_default(
            "get_cast_status",
            json!({"arrival": {"outcome": "arrived"}, "charging": false, "phase": null, "plot": null}),
        );

        let mut industry = HashMap::new();
        industry.insert(
            "type:emergency printer".into(),
            IndustrySlot {
                module_id: json!(11),
                type_name: "Emergency Printer".into(),
                state: IndustryJobState::Idle,
                recipe_id: None,
            },
        );
        let snap = crate::safety::snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [0.0, 0.0, 0.0], "speed": 0.0}),
            &json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
            &json!({"shell_points": 2.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 2000.0, "hull_damage": 0.0}),
            &json!({"ships": []}),
            &SafetyLimits::default(),
        );
        let world = ArbiterWorld {
            tick: 1,
            now_ms: 1_000,
            snap,
            ws: WorldState::default(),
            chain_state: chain(
                &WorldState::default(),
                &RiskEnvelope::default(),
                &SafetyCalibration::default(),
            ),
            industry,
            cargo_counts: HashMap::new(),
            fitted_leap_id: Some(json!(22)),
            fitted_miner_id: Some(json!(55)),
            fitted_weapon_id: None,
            fitted_weapon_range_m: 0.0,
            fitted_weapon_aimed: false,
            has_cast_gear: false,
            craft_held_reason: None,
            ship_is_busy: false,
            active_duel_assessment: None,
        };
        let opts = RunOptions::default();

        assert!(
            execute_arbiter_command(
                &mut client,
                &world,
                &ShipCommand::StartCraft {
                    machine_key: "type:emergency printer".into(),
                    recipe_id: 121,
                    runs: 2,
                    keep: Vec::new(),
                },
                0.0,
                &opts,
            )
            .await
            .is_ok()
        );
        assert!(
            execute_arbiter_command(
                &mut client,
                &world,
                &ShipCommand::CollectCraft {
                    machine_key: "type:emergency printer".into(),
                    recipe_id: 121,
                    fit: false,
                },
                0.0,
                &opts,
            )
            .await
            .is_ok()
        );
        assert!(
            execute_arbiter_command(
                &mut client,
                &world,
                &ShipCommand::StartMining {
                    target_ball_id: "rock-9".into(),
                },
                0.0,
                &opts,
            )
            .await
            .is_ok()
        );
        assert!(
            execute_arbiter_command(&mut client, &world, &ShipCommand::StopMining, 0.0, &opts)
                .await
                .is_ok()
        );
        assert!(
            execute_arbiter_command(
                &mut client,
                &world,
                &ShipCommand::SetShipPower { powered: true },
                0.0,
                &opts,
            )
            .await
            .is_ok()
        );
        assert!(
            execute_arbiter_command(
                &mut client,
                &world,
                &ShipCommand::CastToPoint {
                    point: [100.0, 200.0, 300.0],
                },
                0.0,
                &opts,
            )
            .await
            .is_ok()
        );

        let args_of = |cmd: &str| {
            client
                .history()
                .iter()
                .find(|c| c.command == cmd)
                .unwrap_or_else(|| panic!("missing {cmd}"))
                .arguments
                .clone()
        };
        assert_eq!(args_of("start_job"), json!({"module_id": 11, "recipe_id": 121, "runs": 2}));
        assert_eq!(args_of("collect_output"), json!({"module_id": 11}));
        assert_eq!(args_of("start_mining"), json!({"module_id": 55, "ball_id": "rock-9"}));
        assert_eq!(args_of("stop_mining"), json!({"module_id": 55}));
        assert_eq!(args_of("set_ship_power"), json!({"on": true}));
        let plot_args = args_of("cast_plot");
        assert_eq!(plot_args["target_id"], json!(0));
        assert_eq!(plot_args["x"], json!(100.0));
        assert_eq!(plot_args["y"], json!(200.0));
        assert_eq!(plot_args["z"], json!(300.0));
        assert_eq!(plot_args["align"], json!(true));
        assert!(
            (plot_args["distance"].as_f64().unwrap() - (100.0f64 * 100.0 + 200.0 * 200.0 + 300.0 * 300.0).sqrt()).abs() < 1e-6
        );
    }

    /// What a daemon without modules sees when it looks at `snap`.
    fn world_of(snap: SafetySnapshot) -> ArbiterWorld {
        let ws = snap.to_world_state(&[]);
        let chain_state = chain(&ws, &RiskEnvelope::default(), &SafetyCalibration::default());
        ArbiterWorld {
            tick: 1,
            now_ms: 1000,
            snap,
            ws,
            chain_state,
            industry: HashMap::new(),
            cargo_counts: HashMap::new(),
            fitted_leap_id: None,
            fitted_miner_id: None,
            fitted_weapon_id: None,
            fitted_weapon_range_m: 0.0,
            fitted_weapon_aimed: false,
            has_cast_gear: false,
            craft_held_reason: None,
            ship_is_busy: false,
            active_duel_assessment: None,
        }
    }

    #[test]
    fn an_escape_is_over_only_where_its_leap_has_brought_the_ship() {
        let speed_after = |speed_mps: f64| {
            world_of(crate::safety::snapshot_from_values(
                &json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [10_000.0, 0.0, 0.0], "speed": speed_mps}),
                &json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
                &json!({"shell_points": 2.0, "shell_points_cap": 100.0}),
                &json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
                &json!({"ships": []}),
                &SafetyLimits::default(),
            ))
        };
        let options = RunOptions::default();
        let escape = EscapeMode { active: true, recoverable: true, ..EscapeMode::default() };
        let mut waits = escape.clone();
        match waits.tick(&speed_after(5_900.0), 0.0, &options) {
            EscapeTick::Active { proposals, .. } => assert!(proposals.is_empty(), "{proposals:?}"),
            over => panic!("the ship still flies: {over:?}"),
        }
        let at_rest = waits.tick(&speed_after(60.0), 0.0, &options);
        assert!(matches!(at_rest, EscapeTick::Resolved { .. }), "{at_rest:?}");
        // A goal that flies on takes the ship over at any speed.
        let mut stepped_aside = EscapeMode { stepped_aside: true, goal_flies_on: true, ..escape };
        let flies_on = stepped_aside.tick(&speed_after(5_900.0), 0.0, &options);
        assert!(matches!(flies_on, EscapeTick::Resolved { .. }), "{flies_on:?}");
    }

    #[test]
    fn escape_mode_does_not_trigger_on_passive_parked_neutral_player_when_chain_is_closed() {
        let limits = SafetyLimits::default();
        let snap = crate::safety::snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
            &json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
            &json!({"shell_points": 2.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
            &json!({"ships": [
                {"ball_id": "neutral-1", "npc": false, "pilot_id": 9999, "pilot_name": "HarmlessMiner", "distance": 12_000.0, "speed": 0.0}
            ]}),
            &limits,
        );
        assert_eq!(snap.nearby_players.len(), 1);
        let world = world_of(snap);
        assert!(
            matches!(world.chain_state, ChainState::Closed { .. }),
            "parked neutral miner at 12 km must keep chain Closed"
        );
        let mut escape = EscapeMode::default();
        let tick = escape.tick(&world, 0.0, &RunOptions::default());
        assert!(
            matches!(tick, EscapeTick::Nominal),
            "EscapeMode must stay Nominal for parked neutral pilot when chain is Closed"
        );
    }

    #[test]
    fn frail_mycena_attack_replay_casts_away_with_cast_gear_and_leaps_without_cast_gear() {
        // Reproduces live 2:25 AM EST incident: 4 NPC Frail Mycena attacking at 0.8-2.0 km with
        // external_k 2.7 K (in shade), internal_k 371 K, cap 257 MJ, hull damage rising.
        let limits = SafetyLimits::default();
        let snap = crate::safety::snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 30000001, "position": [0.0, 0.0, 0.0], "speed": 10.0}),
            &json!({"external": 2.7, "internal": 371.1, "overheat_at": 500.0}),
            &json!({"shell_points": 22.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 1681.7, "hull_damage": 418.3, "capacitor": 257.15, "capacitor_capacity": 257.16, "fuel": 1473.6}),
            &json!({"ships": [
                {"ball_id": "m1", "npc": true, "name": "Frail Mycena", "distance": 795.0, "speed": 60.0, "attacking_me": true, "targeting_me": true},
                {"ball_id": "m2", "npc": true, "name": "Frail Mycena", "distance": 819.0, "speed": 60.0, "attacking_me": true, "targeting_me": true},
                {"ball_id": "m3", "npc": true, "name": "Frail Mycena", "distance": 1508.0, "speed": 60.0, "attacking_me": true, "targeting_me": true},
                {"ball_id": "m4", "npc": true, "name": "Frail Mycena", "distance": 2075.0, "speed": 60.0, "attacking_me": true, "targeting_me": true}
            ]}),
            &limits,
        );
        let mut ws = snap.to_world_state(&[]);
        ws.suns = vec![[100_000_000.0, 0.0, 0.0]];
        ws.sun_pos = [100_000_000.0, 0.0, 0.0];
        ws.ship_params.has_online_leap = true;
        ws.ship_params.leap_speed_mps = 2_078.0;
        ws.threats.npc_fire_only = true;
        ws.threats.attacking_me = true;
        ws.threats.targeting_me = true;
        ws.threats.under_active_fire = true;
        ws.threats.hull_damage_rose = true;
        ws.atlas_shades = vec![[250_000.0, 0.0, 0.0]];
        let cal = SafetyCalibration::default();
        let env = RiskEnvelope::default();
        let chain_state = chain(&ws, &env, &cal);
        assert!(matches!(chain_state, ChainState::Open { .. }));

        // Case 1: Torchlighter + Cast Torch fitted -> MUST propose ShipCommand::EscapeCast, NEVER sublight FlyToPoint!
        let world_cast = ArbiterWorld {
            tick: 1,
            now_ms: 10_000,
            snap: snap.clone(),
            ws: ws.clone(),
            chain_state: chain_state.clone(),
            industry: HashMap::new(),
            cargo_counts: HashMap::new(),
            fitted_leap_id: Some(json!(22)),
            fitted_miner_id: None,
            fitted_weapon_id: None,
            fitted_weapon_range_m: 0.0,
            fitted_weapon_aimed: false,
            has_cast_gear: true,
            craft_held_reason: None,
            ship_is_busy: false,
            active_duel_assessment: None,
        };
        let mut escape = EscapeMode::default();
        match escape.tick(&world_cast, 298.0, &RunOptions::default()) {
            EscapeTick::Active { proposals, .. } => {
                assert!(
                    proposals.iter().any(|p| matches!(p.command, ShipCommand::EscapeCast)),
                    "with casting gear under Frail Mycena fire, must EscapeCast immediately: {proposals:?}"
                );
                assert!(
                    !proposals.iter().any(|p| matches!(p.command, ShipCommand::FlyToPoint { activate_leap: false, .. })),
                    "must never sublight crawl under fire: {proposals:?}"
                );
            }
            other => panic!("expected EscapeTick::Active, got {other:?}"),
        }

        // Case 2: cast on backoff (or no cast gear) -> MUST engage Leap (activate_leap: true), NEVER sublight crawl!
        escape.note_cast_failed(10_000);
        let world_leap = ArbiterWorld {
            tick: 2,
            now_ms: 11_000,
            has_cast_gear: false,
            ..world_cast
        };
        match escape.tick(&world_leap, 298.0, &RunOptions::default()) {
            EscapeTick::Active { proposals, .. } => {
                let fly = proposals.iter().find_map(|p| match &p.command {
                    ShipCommand::FlyToPoint {
                        point,
                        activate_leap,
                        ..
                    } => Some((*point, *activate_leap)),
                    _ => None,
                });
                let (latched_pt, used_leap) = fly.expect("expected FlyToPoint");
                assert!(
                    used_leap,
                    "without cast gear under fire, must engage Leap (activate_leap=true), never sublight crawl: {proposals:?}"
                );
                // Tick 3: even if an orthogonal shade candidate appears 1 s later while leaping,
                // EscapeMode must stay latched and not spam fly_to or flip targets.
                let mut ws3 = world_leap.ws.clone();
                ws3.leaping = true;
                ws3.atlas_shades = vec![[0.0, 250_000.0, 0.0]];
                let world_leap3 = ArbiterWorld {
                    tick: 3,
                    now_ms: 12_000,
                    ws: ws3,
                    ..world_leap
                };
                match escape.tick(&world_leap3, 298.0, &RunOptions::default()) {
                    EscapeTick::Active {
                        proposals: props3, ..
                    } => {
                        assert!(
                            !props3.iter().any(|p| matches!(p.command, ShipCommand::FlyToPoint { .. })),
                            "must stay latched while leaping instead of flipping orthogonal targets: {props3:?}"
                        );
                        assert_eq!(escape.last_escape_fly.map(|(p, _)| p), Some(latched_pt));
                    }
                    other => panic!("expected EscapeTick::Active, got {other:?}"),
                }
            }
            other => panic!("expected EscapeTick::Active, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn emergency_park_preempts_missions_flies_to_nearest_shade_and_holds() {
        let dir = temp_dir("park_now");
        let ctrl_path = dir.join("daemon.control.json");
        let status_path = dir.join("daemon.status.json");
        let stack_path = dir.join("stack.toml");
        let travel_path = dir.join("travel.json");
        std::fs::write(&travel_path, r#"[{"do": "travel", "point": [90000.0, 0.0, 0.0]}]"#).unwrap();
        crate::stack::save_stack_file(
            &stack_path,
            &crate::stack::StackFile {
                format: 1,
                missions: vec![crate::stack::StackFileEntry {
                    id: "far-trip".into(),
                    priority: 1,
                    path: travel_path.display().to_string(),
                    params: BTreeMap::new(),
                }],
            },
        )
        .unwrap();
        crate::daemon::write_park_request(&ctrl_path, "alarm triggered").unwrap();

        let mut client = MockClient::new();
        client.set_default(
            "get_ship_state",
            json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [10_000.0, 0.0, 0.0], "speed": 20.0}),
        );
        // Tick 1: sunlit -> park flies to nearest shade behind ast-1.
        // Tick 2: shaded and moving -> park issues Stop and transitions to parked_in_shade.
        client.push_reply(
            "get_temperature",
            json!({"external": 480.0, "internal": 200.0, "overheat_at": 500.0}),
        );
        client.set_default(
            "get_temperature",
            json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
        );
        client.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
        client.set_default(
            "get_vitals",
            json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
        );
        client.set_default("list_ships", json!({"ships": []}));
        client.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
        client.set_default("get_flight_input", json!({"guided": {"flight": null}}));
        client.set_default("get_cast_status", json!({"plotted": false}));
        client.set_default("list_abilities", json!({"ship_powered": true, "abilities": []}));
        client.set_default("list_modules", json!({"modules": []}));
        client.set_default("list_cargo", json!({"items": []}));
        client.set_default("list_overview", json!({"objects": []}));
        client.set_default("list_landmarks", json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}));
        client.set_default(
            "list_nearby",
            json!({"objects": [{"ball_id": "ast-1", "category_name": "Asteroid", "type_name": "Silicate", "distance": 1_500.0}]}),
        );
        client.set_default(
            "get_direction",
            json!({"direction": [1.0, 0.0, 0.0], "centre_distance": 1_700.0, "distance": 1_500.0}),
        );
        client.set_default("get_collision_shapes", json!({"shapes": []}));
        client.set_default("fly_to", json!({"ok": true}));
        client.set_default("stop", json!({"ok": true}));

        let cfg = DaemonConfig {
            stack_file: stack_path,
            control_file: ctrl_path.clone(),
            status_file: status_path.clone(),
            atlas_path: Some(dir.join("atlas.json")),
            overlay_path: None,
            duel_policy_path: None,
            fight_back: false,
            hooks: Vec::new(),
            detour_hook: None,
            render_off: false,
            tick_interval: Duration::ZERO,
            max_ticks: 2,
        };
        let _rep = run_arbiter_daemon_session(
            &mut client,
            &no_connection,
            &cfg,
            &LocalOverlay::default(),
            &RunOptions {
                external_lease_renewer: true,
                poll_interval: Duration::ZERO,
                ..RunOptions::default()
            },
            0,
            EventSignals::new(),
            LeaseHeartbeat::new(),
        )
        .await
        .unwrap();

        let fly_calls: Vec<_> = client.history().iter().filter(|c| c.command == "fly_to").collect();
        assert!(!fly_calls.is_empty(), "park while sunlit must fly to nearest certified shade");
        assert!(
            fly_calls.iter().all(|c| c.arguments["x"].as_f64().unwrap_or(0.0) < 50_000.0),
            "park must preempt the 90 km mission destination: {fly_calls:?}"
        );
        assert!(client.history().iter().any(|c| c.command == "stop"), "park in shade must stop");
        let persisted = ArbiterState::load(&dir.join("daemon_state.json")).unwrap();
        assert!(persisted.goals.is_empty(), "park must clear active mission goals");
        assert!(ctrl_path.exists(), "park control file must remain active until cleared");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn should_use_leap_reuses_dropped_leap_resume_cap_for_multitank_legs() {
        let snap = crate::safety::snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [0.0, 0.0, 0.0], "speed": 0.0}),
            &json!({"external": 520.0, "internal": 150.0, "overheat_at": 500.0}),
            &json!({"shell_points": 2.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 175.0, "capacitor_capacity": 257.2}),
            &json!({"ships": []}),
            &SafetyLimits::default(),
        );
        let mut ws = snap.to_world_state(&[]);
        ws.ship_params.has_online_leap = true;
        ws.ship_params.leap_speed_mps = 2_073.0;
        ws.cap_mj = 175.0; // ~68% cap -> >= 65% sunlit multi-tank resume threshold
        ws.cap_max_mj = 257.2;
        let world = ArbiterWorld {
            tick: 1,
            now_ms: 1_000,
            snap,
            ws,
            chain_state: chain(
                &WorldState::default(),
                &RiskEnvelope::default(),
                &SafetyCalibration::default(),
            ),
            industry: HashMap::new(),
            cargo_counts: HashMap::new(),
            fitted_leap_id: Some(json!(22)),
            fitted_miner_id: None,
            fitted_weapon_id: None,
            fitted_weapon_range_m: 0.0,
            fitted_weapon_aimed: false,
            has_cast_gear: false,
            craft_held_reason: None,
            ship_is_busy: false,
            active_duel_assessment: None,
        };
        assert!(should_use_leap(&world, 98_000.0), "98 km dropped Leap in sunlight must resume at 175 MJ");
        assert!(should_use_leap(&world, 500_000.0), "500 km multi-tank leg in sunlight must resume at 68% cap");
    }

    #[tokio::test]
    async fn idle_arbiter_refuels_from_cargo_restores_power_and_alarms_on_low_fuel_reserve() {
        let dir = temp_dir("fuel_guard");
        let log_path = dir.join("watch.ndjson");
        let sink = crate::telemetry::LogSink::spawn(&log_path, "gmind-daemon").unwrap();

        let mut raw = MockClient::new();
        raw.set_default(
            "get_ship_state",
            json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
        );
        raw.set_default(
            "get_temperature",
            json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
        );
        raw.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
        // Tick 1: bays dry (0 kg) + ship unpowered; after refuel bays are 200 kg so tick 2 restores power,
        // while total fuel (200 + 100 = 300 kg < 500 kg reserve) emits decision/fuel_low.
        raw.push_reply(
            "get_vitals",
            json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 0.0}),
        );
        raw.set_default(
            "get_vitals",
            json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 200.0}),
        );
        raw.set_default("list_ships", json!({"ships": []}));
        raw.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
        raw.set_default("get_flight_input", json!({"guided": {"flight": null}}));
        raw.set_default("get_cast_status", json!({"plotted": false}));
        raw.set_default("list_abilities", json!({"ship_powered": false, "abilities": []}));
        raw.set_default("list_modules", json!({"modules": []}));
        raw.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 5001, "type_name": "D-Fuel", "type_id": 98667, "is_fuel": true, "quantity": 100.0}]}),
        );
        raw.set_default("list_overview", json!({"objects": []}));
        raw.set_default("list_landmarks", json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}));
        raw.set_default("list_nearby", json!({"objects": []}));
        raw.set_default("refuel", json!({"loads": 1, "pending": false}));
        raw.set_default("set_ship_power", json!({"ok": true}));

        let mut logged = crate::telemetry::LoggingClient::new(raw, sink.clone());
        let cfg = DaemonConfig {
            stack_file: dir.join("missing.toml"),
            control_file: dir.join("daemon.control.json"),
            status_file: dir.join("daemon.status.json"),
            atlas_path: Some(dir.join("atlas.json")),
            overlay_path: None,
            duel_policy_path: None,
            fight_back: false,
            hooks: Vec::new(),
            detour_hook: None,
            render_off: false,
            tick_interval: Duration::ZERO,
            max_ticks: 2,
        };
        let _rep = run_arbiter_daemon_session(
            &mut logged,
            &no_connection,
            &cfg,
            &LocalOverlay::default(),
            &RunOptions {
                external_lease_renewer: true,
                poll_interval: Duration::ZERO,
                log: Some(sink.clone()),
                ..RunOptions::default()
            },
            0,
            EventSignals::new(),
            LeaseHeartbeat::new(),
        )
        .await
        .unwrap();
        sink.flush();
        let inner = logged.into_inner();
        drop(sink);

        assert!(inner.history().iter().any(|c| c.command == "refuel" && c.arguments == json!({"item_id": 5001})));
        assert!(inner.history().iter().any(|c| c.command == "set_ship_power" && c.arguments == json!({"on": true})));
        let body = std::fs::read_to_string(&log_path).unwrap();
        assert!(body.contains("\"kind\":\"decision\",\"name\":\"fuel_guard\""), "{body}");
        assert!(body.contains("\"kind\":\"decision\",\"name\":\"fuel_low\""), "{body}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn arbiter_drops_failing_goal_with_goal_failed_and_reconciles_stack_removals() {
        let dir = temp_dir("fail_reconcile");
        let log_path = dir.join("watch.ndjson");
        let status_path = dir.join("daemon.status.json");
        let stack_path = dir.join("stack.toml");
        let bad_cast = dir.join("bad_cast.json");
        let keep_travel = dir.join("keep_travel.json");
        std::fs::write(&bad_cast, r#"[{"do": "cast", "point": [100000.0, 0.0, 0.0]}]"#).unwrap();
        std::fs::write(&keep_travel, r#"[{"do": "travel", "point": [90000.0, 0.0, 0.0]}]"#).unwrap();
        crate::stack::save_stack_file(
            &stack_path,
            &crate::stack::StackFile {
                format: 1,
                missions: vec![
                    crate::stack::StackFileEntry {
                        id: "bad-cast".into(),
                        priority: 1,
                        path: bad_cast.display().to_string(),
                        params: BTreeMap::new(),
                    },
                    crate::stack::StackFileEntry {
                        id: "long-route".into(),
                        priority: 2,
                        path: keep_travel.display().to_string(),
                        params: BTreeMap::new(),
                    },
                ],
            },
        )
        .unwrap();

        let sink = crate::telemetry::LogSink::spawn(&log_path, "gmind-daemon").unwrap();
        let mut raw = MockClient::new();
        raw.set_default(
            "get_ship_state",
            json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
        );
        raw.set_default(
            "get_temperature",
            json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
        );
        raw.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
        raw.set_default(
            "get_vitals",
            json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 500.0}),
        );
        raw.set_default("list_ships", json!({"ships": []}));
        raw.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
        raw.set_default("get_flight_input", json!({"guided": {"flight": null}}));
        raw.set_default("get_cast_status", json!({"plotted": false}));
        raw.set_default("list_abilities", json!({"ship_powered": true, "abilities": []}));
        raw.set_default("list_modules", json!({"modules": []}));
        raw.set_default("list_cargo", json!({"items": []}));
        raw.set_default("list_overview", json!({"objects": []}));
        raw.set_default("list_landmarks", json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}));
        raw.set_default("list_nearby", json!({"objects": []}));
        raw.set_default("fly_to", json!({"ok": true}));
        // Force invalid_params on get_cast_quote so bad-cast drops immediately on attempt 1!
        raw.push_error(
            "get_cast_quote",
            gmind_client::GameError::new(-32602, "invalid_params", "bad cast param"),
        );

        let mut logged = crate::telemetry::LoggingClient::new(raw, sink.clone());
        let cfg = DaemonConfig {
            stack_file: stack_path.clone(),
            control_file: dir.join("daemon.control.json"),
            status_file: status_path.clone(),
            atlas_path: Some(dir.join("atlas.json")),
            overlay_path: None,
            duel_policy_path: None,
            fight_back: false,
            hooks: Vec::new(),
            detour_hook: None,
            render_off: false,
            tick_interval: Duration::ZERO,
            max_ticks: 2,
        };
        let _ = run_arbiter_daemon_session(
            &mut logged,
            &no_connection,
            &cfg,
            &LocalOverlay::default(),
            &RunOptions {
                external_lease_renewer: true,
                poll_interval: Duration::ZERO,
                log: Some(sink.clone()),
                ..RunOptions::default()
            },
            0,
            EventSignals::new(),
            LeaseHeartbeat::new(),
        )
        .await
        .unwrap();
        sink.flush();

        let state_after_fail = ArbiterState::load(&dir.join("daemon_state.json")).unwrap();
        assert!(
            !state_after_fail.goals.iter().any(|g| g.id == "bad-cast"),
            "fatal invalid_params must drop failing goal immediately"
        );
        assert!(
            state_after_fail.goals.iter().any(|g| g.id == "long-route"),
            "other valid goals stay active"
        );
        let body = std::fs::read_to_string(&log_path).unwrap();
        assert!(body.contains("\"kind\":\"decision\",\"name\":\"goal_failed\""), "{body}");
        let removals = || {
            let removed = decisions(&log_path).into_iter().filter(|r| r["name"] == "goal_removed");
            removed.map(|r| r["payload"].clone()).collect::<Vec<_>>()
        };
        assert_eq!(removals(), [json!(null); 0], "a failed goal is not a removed one");

        // Now empty stack.toml (missions = []) -> declarative reconciliation must remove long-route!
        crate::stack::save_stack_file(
            &stack_path,
            &crate::stack::StackFile {
                format: 1,
                missions: vec![],
            },
        )
        .unwrap();
        let _ = run_arbiter_daemon_session(
            &mut logged,
            &no_connection,
            &cfg,
            &LocalOverlay::default(),
            &RunOptions {
                external_lease_renewer: true,
                poll_interval: Duration::ZERO,
                log: Some(sink.clone()),
                ..RunOptions::default()
            },
            0,
            EventSignals::new(),
            LeaseHeartbeat::new(),
        )
        .await
        .unwrap();
        let state_after_empty = ArbiterState::load(&dir.join("daemon_state.json")).unwrap();
        assert!(
            state_after_empty.goals.is_empty(),
            "emptying stack.toml must remove active goals from daemon_state.json"
        );
        sink.flush();
        let reason = "removed from stack manifest";
        assert_eq!(removals(), [json!({"goal_id": "long-route", "reason": reason})]);

        drop(logged);
        drop(sink);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn arbiter_state_persists_recent_escape_points_and_defaults_on_legacy_json() {
        let dir = std::env::temp_dir().join(format!(
            "gmind_arbiter_recent_pts_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("daemon_state.json");

        // Legacy JSON without `recent_escape_points` deserializes cleanly.
        let legacy = json!({
            "version": 1,
            "goals": [],
            "updated_ms": 1000
        });
        std::fs::write(&path, serde_json::to_string_pretty(&legacy).unwrap()).unwrap();
        let loaded_legacy = ArbiterState::load(&path).unwrap();
        assert!(loaded_legacy.recent_escape_points.is_empty());

        // Round-trip persistence of recent escape points.
        let mut st = ArbiterState {
            recent_escape_points: vec![
                [250_000_000_000.0, 10_000.0, -120_000_000_000.0],
                [-180_000_000_000.0, 40_000_000_000.0, 210_000_000_000.0],
            ],
            ..ArbiterState::default()
        };
        st.save(&path).unwrap();
        let loaded = ArbiterState::load(&path).unwrap();
        assert_eq!(loaded.recent_escape_points, st.recent_escape_points);

        // One of two goals has a step with a field that no version knows any more.
        let steps = crate::step::parse_mission_str(r#"[{"do": "creche_exit"}]"#).unwrap();
        st.goals = ["old", "new"].map(|id| mission_to_active_goal(id, 1, "sha", &steps).unwrap()).into();
        st.completed_missions.insert("done:sha".into());
        let mut saved = serde_json::to_value(&st).unwrap();
        assert_eq!(saved["goals"][0]["goal"]["step"]["do"], "creche_exit");
        saved["goals"][0]["goal"]["step"]["by_boat"] = json!(true);
        std::fs::write(&path, saved.to_string()).unwrap();
        st.goals.remove(0);
        assert_eq!(ArbiterState::load(&path).unwrap(), st);
        std::fs::write(&path, "[]").unwrap();
        assert!(ArbiterState::load(&path).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn escape_mode_varies_away_then_shade_on_latch_and_holds_hysteresis() {
        let base_escape = [150_000.0, 0.0, 0.0];
        let shade_pt = [160_000.0, 10_000.0, 0.0];
        let mut ws = WorldState {
            pos: [0.0, 0.0, 0.0],
            ..WorldState::default()
        };
        ws.threats.under_active_fire = true;
        ws.threats.attacker_pos = Some([-5_000.0, 0.0, 0.0]);
        let plan = BackupPlan {
            primitive: BackupPrimitive::AwayThenShade {
                escape_point: base_escape,
                shade_occluder_id: Some("occ-1".into()),
                shade_point: shade_pt,
                in_kill_zone: false,
                undock_first: false,
            },
            use_thermal_salve: false,
            use_psyche_inoc: false,
            recharge_to_mj: None,
            outcome: ghost_world::safety_filter::RolloutOutcome {
                survived_to_safe: true,
                survival_time_s: 30.0,
                new_shell_injuries: 0.0,
                hull_lost_frac: 0.0,
                in_kill_zone: false,
                from_atlas_fallback: false,
                is_hold: false,
                salves_used: 0,
                time_to_safe_s: 30.0,
                peak_heat_grace: 0.1,
                peak_internal_k: 200.0,
                end_cap_mj: 200.0,
                certified: true,
            },
        };
        let snap = SafetySnapshot {
            in_space: true,
            ship_ball_id: Some("self-1".into()),
            ship_name: "Scout".into(),
            ship_type: "Reflex".into(),
            solar_system_id: 30_000_001,
            position: Some([0.0, 0.0, 0.0]),
            speed: 0.0,
            max_speed: None,
            external_k: 650.0,
            internal_k: 200.0,
            overheat_at_k: 500.0,
            shell_points: 0.0,
            shell_points_cap: 100.0,
            heat_grace: 0.0,
            heat_triggered: false,
            heat_immune: false,
            strain_grace: 0.0,
            strain_armed: false,
            strain_triggered: false,
            corruption_grace: 0.0,
            corruption_armed: false,
            corruption_triggered: false,
            corruption_immune: false,
            hull_hp: 2100.0,
            hull_damage: 0.0,
            capacitor: 200.0,
            capacitor_capacity: 250.0,
            fuel: Some(400.0),
            danger: None,
            stranded: false,
            nearby_players: Vec::new(),
            all_players: Vec::new(),
            raider: None,
            aggressors: Vec::new(),
        };
        let world1 = ArbiterWorld {
            tick: 1,
            now_ms: 10_000,
            snap: snap.clone(),
            ws: ws.clone(),
            chain_state: ChainState::Open {
                contact: ghost_world::safety_filter::SafetyContact::Hit,
                reason: "under fire".into(),
                plan: Some(plan.clone()),
            },
            industry: HashMap::new(),
            cargo_counts: HashMap::new(),
            fitted_leap_id: Some(json!(101)),
            fitted_miner_id: None,
            fitted_weapon_id: None,
            fitted_weapon_range_m: 0.0,
            fitted_weapon_aimed: false,
            has_cast_gear: false,
            craft_held_reason: None,
            ship_is_busy: false,
            active_duel_assessment: None,
        };

        let opts = RunOptions::default();
        let mut esc = EscapeMode::default();
        let t1 = esc.tick(&world1, 0.0, &opts);
        let first_pt = match t1 {
            EscapeTick::Active { proposals, .. } => proposals
                .iter()
                .find_map(|p| match p.command {
                    ShipCommand::FlyToPoint { point, .. } => Some(point),
                    _ => None,
                })
                .expect("expected FlyToPoint escape proposal"),
            other => panic!("expected Active escape tick, got {other:?}"),
        };
        // Varied away from the exact baseline coordinate while staying strictly away from threat.
        assert!(norm(sub(first_pt, base_escape)) > 5_000.0);
        assert!(norm(sub(first_pt, [-5_000.0, 0.0, 0.0])) >= 60_000.0);
        assert_eq!(esc.last_escape_fly.map(|(p, _)| p), Some(first_pt));

        // On the next tick 1 s later, hysteresis keeps the exact same latched coordinate.
        let mut world2 = world1.clone();
        world2.tick = 2;
        world2.now_ms = 11_000;
        let _ = esc.tick(&world2, 0.0, &opts);
        assert_eq!(esc.last_escape_fly.map(|(p, _)| p), Some(first_pt));

        // The order that restores the power goes out together with the flight.
        world2.snap.max_speed = Some(0.0);
        assert!(world2.is_held_still());
        world2.ws.ship_powered = false;
        assert!(!world2.is_held_still());
    }

    #[test]
    fn a_ship_that_was_hit_rests_only_where_nothing_else_tells_of_a_danger() {
        let rests = |change: fn(&mut WorldState)| {
            let mut ws = WorldState { external_k: 2.7, internal_k: 100.0, ..Default::default() };
            ws.threats.hull_damage_rose = true;
            change(&mut ws);
            is_safe_but_hurt(&ws, &RiskEnvelope::default(), &SafetyCalibration::default())
        };
        assert!(rests(|_| ()));
        assert!(!rests(|ws| ws.threats.under_active_fire = true));
        assert!(!rests(|ws| ws.threats.known_hostile_evade = true));
    }

    #[test]
    fn escape_mode_leaps_past_12km_first_against_close_player_attacker_then_casts() {
        let attacker = [5_000.0, 0.0, 0.0];
        let mut ws = WorldState {
            pos: [0.0, 0.0, 0.0],
            cap_mj: 200.0,
            fuel_kg: 400.0,
            internal_k: 120.0,
            ..WorldState::default()
        };
        ws.threats.under_active_fire = true;
        ws.threats.attacking_me = true;
        ws.threats.npc_fire_only = false;
        ws.threats.attacker_pos = Some(attacker);
        ws.threats.nearest_player_m = Some(5_000.0);

        let snap = SafetySnapshot {
            in_space: true,
            ship_ball_id: Some("self-1".into()),
            ship_name: "Scout".into(),
            ship_type: "Reflex".into(),
            solar_system_id: 30_000_001,
            position: Some([0.0, 0.0, 0.0]),
            speed: 0.0,
            max_speed: None,
            external_k: 650.0,
            internal_k: 120.0,
            overheat_at_k: 500.0,
            shell_points: 0.0,
            shell_points_cap: 100.0,
            heat_grace: 0.0,
            heat_triggered: false,
            heat_immune: false,
            strain_grace: 0.0,
            strain_armed: false,
            strain_triggered: false,
            corruption_grace: 0.0,
            corruption_armed: false,
            corruption_triggered: false,
            corruption_immune: false,
            hull_hp: 2100.0,
            hull_damage: 0.0,
            capacitor: 200.0,
            capacitor_capacity: 257.0,
            fuel: Some(400.0),
            danger: None,
            stranded: false,
            nearby_players: Vec::new(),
            all_players: Vec::new(),
            raider: None,
            aggressors: Vec::new(),
        };

        // Tick 1: attacker at 5 km -> must Leap clear (NOT stationary EscapeCast) even with cast gear!
        let world1 = ArbiterWorld {
            tick: 1,
            now_ms: 10_000,
            snap: snap.clone(),
            ws: ws.clone(),
            chain_state: ChainState::Open {
                contact: ghost_world::safety_filter::SafetyContact::Hit,
                reason: "under player fire".into(),
                plan: None,
            },
            industry: HashMap::new(),
            cargo_counts: HashMap::new(),
            fitted_leap_id: Some(json!(101)),
            fitted_miner_id: None,
            fitted_weapon_id: None,
            fitted_weapon_range_m: 0.0,
            fitted_weapon_aimed: false,
            has_cast_gear: true,
            craft_held_reason: None,
            ship_is_busy: false,
            active_duel_assessment: None,
        };
        let opts = RunOptions::default();
        let mut esc = EscapeMode::default();
        match esc.tick(&world1, 0.0, &opts) {
            EscapeTick::Active { proposals, .. } => {
                assert!(
                    !proposals
                        .iter()
                        .any(|p| matches!(p.command, ShipCommand::EscapeCast)),
                    "must NOT stationary-cast inside 12 km of armed player attacker: {proposals:?}"
                );
                assert!(
                    proposals.iter().any(|p| matches!(
                        p.command,
                        ShipCommand::FlyToPoint {
                            activate_leap: true,
                            ..
                        }
                    )),
                    "expected emergency Leap out past 12 km first: {proposals:?}"
                );
            }
            other => panic!("expected Active escape tick, got {other:?}"),
        }

        // Tick 2: ship has Leaped past 15 km FCU range (now 18 km from attacker, leaping=true) ->
        // must deactivate Leap and immediately EscapeCast!
        let mut world2 = world1.clone();
        world2.tick = 2;
        world2.now_ms = 12_500;
        world2.ws.pos = [-13_000.0, 0.0, 0.0];
        world2.ws.leaping = true;
        world2.ws.threats.nearest_player_m = Some(18_000.0);
        world2.snap.position = Some([-13_000.0, 0.0, 0.0]);
        match esc.tick(&world2, 0.0, &opts) {
            EscapeTick::Active { proposals, .. } => {
                assert!(
                    proposals
                        .iter()
                        .any(|p| matches!(p.command, ShipCommand::DeactivateLeap)),
                    "expected DeactivateLeap once past 15 km: {proposals:?}"
                );
                assert!(
                    proposals
                        .iter()
                        .any(|p| matches!(p.command, ShipCommand::EscapeCast)),
                    "expected EscapeCast once past 15 km: {proposals:?}"
                );
            }
            other => panic!("expected Active escape tick, got {other:?}"),
        }

        // Pre-hit FCU quad-laser guard: a hostile/unknown sighted at 14 km BEFORE any combat hit
        // (known_hostile_evade=true, attacking_me=false, under_active_fire=false) MUST Leap clear
        // immediately on tick 1 instead of attempting a stationary 12 s Cast.
        let mut pre_hit = world1;
        pre_hit.tick = 1;
        pre_hit.ws.pos = [0.0, 0.0, 0.0];
        pre_hit.snap.position = Some([0.0, 0.0, 0.0]);
        pre_hit.snap.aggressors.clear();
        pre_hit.ws.threats.under_active_fire = false;
        pre_hit.ws.threats.attacking_me = false;
        pre_hit.ws.threats.targeting_me = false;
        pre_hit.ws.threats.attacker_pos = None;
        pre_hit.ws.threats.known_hostile_evade = true;
        pre_hit.ws.threats.known_hostile_pos = Some([14_000.0, 0.0, 0.0]);
        pre_hit.ws.threats.nearest_player_m = Some(14_000.0);
        let mut esc_pre = EscapeMode::default();
        match esc_pre.tick(&pre_hit, 0.0, &opts) {
            EscapeTick::Active { proposals, .. } => {
                assert!(
                    !proposals
                        .iter()
                        .any(|p| matches!(p.command, ShipCommand::EscapeCast)),
                    "must NOT stationary-cast inside 15 km pre-hit against FCU threat: {proposals:?}"
                );
                assert!(
                    proposals.iter().any(|p| matches!(
                        p.command,
                        ShipCommand::FlyToPoint {
                            activate_leap: true,
                            ..
                        }
                    )),
                    "expected immediate pre-hit Leap clear past 15 km: {proposals:?}"
                );
            }
            other => panic!("expected Active escape tick for pre-hit 14 km threat, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn arbiter_preemptively_prints_field_fuel_and_logs_fuel_headroom() {
        let dir = temp_dir("preemptive_fuel");
        let log_path = dir.join("watch.ndjson");
        let sink = crate::telemetry::LogSink::spawn(&log_path, "gmind-daemon").unwrap();

        let mut raw = MockClient::new();
        raw.set_default(
            "get_ship_state",
            json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 30_000_002, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
        );
        raw.set_default(
            "get_temperature",
            json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
        );
        raw.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
        raw.set_default(
            "get_vitals",
            json!({"hull_hp": 2100.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 257.0, "fuel": 350.0}),
        );
        raw.set_default("list_ships", json!({"ships": []}));
        raw.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
        raw.set_default("get_flight_input", json!({"guided": {"flight": null}}));
        raw.set_default("get_cast_status", json!({"plotted": false}));
        raw.set_default("list_abilities", json!({"ship_powered": true, "modules": []}));
        raw.set_default("list_modules", json!({"modules": []}));
        raw.set_default(
            "list_cargo",
            json!({"items": [
                {"type_name": "D-Fuel", "type_id": 98667, "is_fuel": true, "quantity": 100.0},
                {"type_name": "Oxidiser", "type_id": 98215, "quantity": 45.0},
                {"type_name": "Organics", "type_id": 96697, "quantity": 600.0}
            ]}),
        );
        raw.push_reply(
            "list_industry",
            json!({"modules": [{"module_id": 88, "name": "Emergency Printer", "job": {"state": "idle"}}]}),
        );
        raw.set_default(
            "list_industry",
            json!({"modules": [{"module_id": 88, "name": "Emergency Printer", "job": {"state": "ready"}}]}),
        );
        raw.set_default("list_overview", json!({"objects": []}));
        raw.set_default("list_landmarks", json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}));
        raw.set_default("list_nearby", json!({"objects": []}));
        raw.set_default("start_job", json!({"ok": true}));
        raw.set_default("collect_output", json!({"ok": true}));

        let mut overlay = LocalOverlay::default();
        overlay.fuel.home_system_id = Some(30_000_001);
        overlay.fuel.return_casts_from_away = Some(4);
        overlay.fuel.per_cast_fuel_kg = Some(170.0);
        overlay.fuel.escape_reserve_kg = Some(200.0);

        let mut logged = crate::telemetry::LoggingClient::new(raw, sink.clone());
        let cfg = DaemonConfig {
            stack_file: dir.join("missing.toml"),
            control_file: dir.join("daemon.control.json"),
            status_file: dir.join("daemon.status.json"),
            atlas_path: Some(dir.join("atlas.json")),
            overlay_path: None,
            duel_policy_path: None,
            fight_back: false,
            hooks: Vec::new(),
            detour_hook: None,
            render_off: false,
            tick_interval: Duration::ZERO,
            max_ticks: 2,
        };
        let signals = EventSignals::new();
        let _rep = run_arbiter_daemon_session(
            &mut logged,
            &no_connection,
            &cfg,
            &overlay,
            &RunOptions {
                external_lease_renewer: true,
                poll_interval: Duration::ZERO,
                log: Some(sink.clone()),
                ..RunOptions::default()
            },
            0,
            signals,
            LeaseHeartbeat::new(),
        )
        .await
        .unwrap();
        sink.flush();
        let inner = logged.into_inner();
        drop(sink);

        assert!(
            inner.history().iter().any(|c| c.command == "start_job"
                && c.arguments["module_id"] == json!(88)
                && c.arguments["recipe_id"] == json!(RECIPE_FIELD_FUEL_ID)
                && c.arguments["runs"].as_u64().is_some_and(|r| (1..=5).contains(&r))),
            "expected pre-emptive r300 Field Fuel print on Emergency Printer: {:?}",
            inner.history()
        );
        let body = std::fs::read_to_string(&log_path).unwrap();
        assert!(body.contains("\"name\":\"fuel_headroom\""), "{body}");
        assert!(body.contains("\"name\":\"fuel_print\""), "{body}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn bingo_fuel_refuses_outbound_cast_and_auto_queues_configured_home_mission() {
        let dir = temp_dir("bingo_home");
        let log_path = dir.join("watch.ndjson");
        let stack_path = dir.join("stack.toml");
        let survey_path = dir.join("survey.json");
        let home_path = dir.join("home.json");
        std::fs::write(&survey_path, r#"[{"do": "cast", "target_id": 600001}]"#).unwrap();
        std::fs::write(&home_path, r#"[{"do": "wait", "seconds": 1}]"#).unwrap();
        crate::stack::save_stack_file(
            &stack_path,
            &crate::stack::StackFile {
                format: 1,
                missions: vec![crate::stack::StackFileEntry {
                    id: "survey-1".into(),
                    priority: 2,
                    path: survey_path.display().to_string(),
                    params: BTreeMap::new(),
                }],
            },
        )
        .unwrap();

        let sink = crate::telemetry::LogSink::spawn(&log_path, "gmind-daemon").unwrap();
        let mut raw = MockClient::new();
        raw.set_default(
            "get_ship_state",
            json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 30_000_002, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
        );
        raw.set_default(
            "get_temperature",
            json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
        );
        raw.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
        // Away system with 700 kg fuel (0 cargo): 4 return casts * 170 + 200 escape = 880 kg floor.
        raw.set_default(
            "get_vitals",
            json!({"hull_hp": 2100.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 257.0, "fuel": 700.0}),
        );
        raw.set_default("list_ships", json!({"ships": []}));
        raw.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
        raw.set_default("get_flight_input", json!({"guided": {"flight": null}}));
        raw.set_default("get_cast_status", json!({"plotted": false}));
        raw.set_default("list_abilities", json!({"ship_powered": true, "modules": []}));
        raw.set_default("list_modules", json!({"modules": []}));
        raw.set_default("list_cargo", json!({"items": []}));
        raw.set_default("list_overview", json!({"objects": []}));
        raw.set_default("list_landmarks", json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}));
        raw.set_default("list_nearby", json!({"objects": []}));
        raw.set_default(
            "get_cast_quote",
            json!({"castable": true, "arrival": 1.0, "fuel_kg": 170.0, "landing_spread": 50.0, "external_k": 2.7}),
        );
        raw.set_default("cast_plot", json!({"ok": true}));

        let mut overlay = LocalOverlay::default();
        overlay.fuel.home_system_id = Some(30_000_001);
        overlay.fuel.home_mission = Some(home_path.display().to_string());
        overlay.fuel.return_casts_from_away = Some(4);
        overlay.fuel.escape_reserve_kg = Some(200.0);

        let mut logged = crate::telemetry::LoggingClient::new(raw, sink.clone());
        let cfg = DaemonConfig {
            stack_file: stack_path,
            control_file: dir.join("daemon.control.json"),
            status_file: dir.join("daemon.status.json"),
            atlas_path: Some(dir.join("atlas.json")),
            overlay_path: None,
            duel_policy_path: None,
            fight_back: false,
            hooks: Vec::new(),
            detour_hook: None,
            render_off: false,
            tick_interval: Duration::ZERO,
            max_ticks: 2,
        };
        let _rep = run_arbiter_daemon_session(
            &mut logged,
            &no_connection,
            &cfg,
            &overlay,
            &RunOptions {
                external_lease_renewer: true,
                poll_interval: Duration::ZERO,
                log: Some(sink.clone()),
                ..RunOptions::default()
            },
            0,
            EventSignals::new(),
            LeaseHeartbeat::new(),
        )
        .await
        .unwrap();
        sink.flush();
        let inner = logged.into_inner();
        drop(sink);

        // Cast MUST NOT have been plotted (refused at bingo_fuel before cast_plot!).
        assert!(
            !inner.history().iter().any(|c| c.command == "cast_plot"),
            "bingo fuel must refuse outbound cast before cast_plot"
        );
        let body = std::fs::read_to_string(&log_path).unwrap();
        assert!(body.contains("\"name\":\"bingo_fuel\""), "{body}");
        assert!(body.contains("\"name\":\"bingo_home_queued\""), "{body}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn escape_resolved_drop_foreground_emits_goal_failed_and_logs_sunlit_harvest_search() {
        let dir = temp_dir("escape_drop_goal_failed");
        let log_path = dir.join("watch.ndjson");
        let status_path = dir.join("daemon.status.json");
        let stack_path = dir.join("stack.toml");
        let harvest_path = dir.join("harvest.json");
        std::fs::write(
            &harvest_path,
            r#"[{"do": "harvest", "kind": "Ingot", "stock": 100.0, "yields": {"Tetrataenite": 1.0}}]"#,
        )
        .unwrap();
        crate::stack::save_stack_file(
            &stack_path,
            &crate::stack::StackFile {
                format: 1,
                missions: vec![crate::stack::StackFileEntry {
                    id: "survey-hot-site".into(),
                    priority: 1,
                    path: harvest_path.display().to_string(),
                    params: BTreeMap::new(),
                }],
            },
        )
        .unwrap();

        let sink = crate::telemetry::LogSink::spawn(&log_path, "gmind-daemon").unwrap();
        let mut raw = MockClient::new();
        raw.set_default(
            "get_ship_state",
            json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 30_000_002, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
        );
        // Tick 1: extreme 1,100 K sunlight + internal 470 K (Inflight heat escape, drops foreground).
        // Tick 2: shaded (2.7 K) + cool (120 K) -> EscapeTick::Resolved { drop_foreground: true }.
        raw.push_reply(
            "get_temperature",
            json!({"external": 1100.0, "internal": 470.0, "overheat_at": 500.0}),
        );
        raw.set_default(
            "get_temperature",
            json!({"external": 2.7, "internal": 120.0, "overheat_at": 500.0}),
        );
        raw.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
        raw.set_default(
            "get_vitals",
            json!({"hull_hp": 2100.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 257.0, "fuel": 800.0}),
        );
        raw.set_default("list_ships", json!({"ships": []}));
        raw.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
        raw.set_default("get_flight_input", json!({"guided": {"flight": null}}));
        raw.set_default("get_cast_status", json!({"plotted": false}));
        raw.set_default("list_abilities", json!({"ship_powered": true, "modules": []}));
        raw.set_default("list_modules", json!({"modules": []}));
        raw.set_default("list_cargo", json!({"items": []}));
        raw.set_default("list_overview", json!({"objects": []}));
        raw.set_default("list_landmarks", json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}));
        raw.set_default(
            "list_nearby",
            json!({"objects": [{"ball_id": "grist-1", "type_name": "Grist", "group_name": "Asteroid", "distance": 6_000.0}]}),
        );
        raw.set_default(
            "list_signatures",
            json!({"signatures": [{"scan_id": "-1000000000000000099", "title": "Belt", "distance": 260_000.0}]}),
        );
        raw.set_default("stop", json!({"ok": true}));

        let mut logged = crate::telemetry::LoggingClient::new(raw, sink.clone());
        let cfg = DaemonConfig {
            stack_file: stack_path,
            control_file: dir.join("daemon.control.json"),
            status_file: status_path.clone(),
            atlas_path: Some(dir.join("atlas.json")),
            overlay_path: None,
            duel_policy_path: None,
            fight_back: false,
            hooks: Vec::new(),
            detour_hook: None,
            render_off: false,
            tick_interval: Duration::ZERO,
            max_ticks: 2,
        };
        let _rep = run_arbiter_daemon_session(
            &mut logged,
            &no_connection,
            &cfg,
            &LocalOverlay::default(),
            &RunOptions {
                external_lease_renewer: true,
                poll_interval: Duration::ZERO,
                auto_resume: false,
                log: Some(sink.clone()),
                ..RunOptions::default()
            },
            0,
            EventSignals::new(),
            LeaseHeartbeat::new(),
        )
        .await
        .unwrap();
        sink.flush();
        drop(logged);
        drop(sink);

        let body = std::fs::read_to_string(&log_path).unwrap();
        assert!(body.contains("\"name\":\"harvest_search\""), "sunlit heat escape must still log harvest_search: {body}");
        assert!(body.contains("\"Grist\":1"), "{body}");
        assert!(body.contains("\"name\":\"goal_failed\""), "displaced foreground goal must emit goal_failed: {body}");
        assert!(body.contains("\"goal_id\":\"survey-hot-site\""), "{body}");
        assert!(body.contains("displaced by escape"), "{body}");

        let st = crate::daemon::read_daemon_status(&status_path).unwrap().unwrap();
        assert_eq!(st.last_event.as_deref(), Some("goal_failed: survey-hot-site"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn bingo_fuel_with_home_mission_route_queues_go_home_automatically() {
        let dir = temp_dir("bingo_home_route");
        let log_path = dir.join("watch.ndjson");
        let stack_path = dir.join("stack.toml");
        let survey_path = dir.join("survey.json");
        std::fs::write(&survey_path, r#"[{"do": "cast", "target_id": 600001}]"#).unwrap();
        crate::stack::save_stack_file(
            &stack_path,
            &crate::stack::StackFile {
                format: 1,
                missions: vec![crate::stack::StackFileEntry {
                    id: "survey-away".into(),
                    priority: 2,
                    path: survey_path.display().to_string(),
                    params: BTreeMap::new(),
                }],
            },
        )
        .unwrap();

        let sink = crate::telemetry::LogSink::spawn(&log_path, "gmind-daemon").unwrap();
        let mut raw = MockClient::new();
        raw.set_default(
            "get_ship_state",
            json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 30_000_003, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
        );
        raw.set_default(
            "get_temperature",
            json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
        );
        raw.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
        raw.set_default(
            "get_vitals",
            json!({"hull_hp": 2100.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 257.0, "fuel": 700.0}),
        );
        raw.set_default("list_ships", json!({"ships": []}));
        raw.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
        raw.set_default("get_flight_input", json!({"guided": {"flight": null}}));
        raw.set_default("get_cast_status", json!({"plotted": false}));
        raw.set_default("list_abilities", json!({"ship_powered": true, "modules": []}));
        raw.set_default("list_modules", json!({"modules": []}));
        raw.set_default("list_cargo", json!({"items": []}));
        raw.set_default("list_overview", json!({"objects": []}));
        raw.set_default("list_landmarks", json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}));
        raw.set_default("list_nearby", json!({"objects": []}));
        raw.set_default(
            "get_cast_quote",
            json!({"castable": true, "arrival": 1.0, "fuel_kg": 170.0, "landing_spread": 50.0, "external_k": 2.7}),
        );
        raw.set_default("cast_plot", json!({"ok": true}));

        let mut overlay = LocalOverlay::default();
        overlay.fuel.home_system_id = Some(30_000_001);
        overlay.fuel.home_system_name = Some("SYS-HOME".into());
        overlay.fuel.home_point = Some([10_000.0, 0.0, 0.0]);
        overlay.fuel.home_mission = Some("route".into());
        overlay.fuel.return_casts_from_away = Some(4);
        overlay.fuel.escape_reserve_kg = Some(200.0);

        let mut logged = crate::telemetry::LoggingClient::new(raw, sink.clone());
        let cfg = DaemonConfig {
            stack_file: stack_path,
            control_file: dir.join("daemon.control.json"),
            status_file: dir.join("daemon.status.json"),
            atlas_path: Some(dir.join("atlas.json")),
            overlay_path: None,
            duel_policy_path: None,
            fight_back: false,
            hooks: Vec::new(),
            detour_hook: None,
            render_off: false,
            tick_interval: Duration::ZERO,
            max_ticks: 1,
        };
        let _rep = run_arbiter_daemon_session(
            &mut logged,
            &no_connection,
            &cfg,
            &overlay,
            &RunOptions {
                external_lease_renewer: true,
                poll_interval: Duration::ZERO,
                log: Some(sink.clone()),
                ..RunOptions::default()
            },
            0,
            EventSignals::new(),
            LeaseHeartbeat::new(),
        )
        .await
        .unwrap();
        sink.flush();
        drop(logged);
        drop(sink);

        let body = std::fs::read_to_string(&log_path).unwrap();
        assert!(body.contains("\"name\":\"bingo_fuel\""), "{body}");
        assert!(body.contains("\"name\":\"bingo_home_queued\""), "{body}");
        assert!(body.contains("\"mode\":\"route\""), "{body}");

        let st = ArbiterState::load(&dir.join("daemon_state.json")).unwrap();
        assert!(
            st.goals.iter().any(|g| g.id == "bingo-home"
                && matches!(&g.goal, GoalKind::DelegatedStep { step, .. } if matches!(step.as_ref(), Step::GoHome { .. }))),
            "expected bingo-home GoHome goal in daemon_state.json: {:?}",
            st.goals
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn a_session_claims_the_lease_to_act_and_ends_without_acting_once_it_is_lost() {
        let dir = temp_dir("lease_gone");
        let mut client = MockClient::new();
        client.set_default(
            "get_ship_state",
            json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
        );
        client.set_default(
            "get_temperature",
            json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
        );
        client.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
        client.set_default(
            "get_vitals",
            json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 100.0}),
        );
        client.set_default("list_ships", json!({"ships": []}));
        client.set_default(
            "list_cargo",
            json!({"items": [{"item_id": 5001, "type_name": "D-Fuel", "type_id": 98667, "quantity": 100.0}]}),
        );
        client.set_default("refuel", json!({"loads": 1, "pending": false}));
        let cfg = DaemonConfig {
            stack_file: dir.join("missing.toml"),
            control_file: dir.join("daemon.control.json"),
            status_file: dir.join("daemon.status.json"),
            atlas_path: None,
            overlay_path: None,
            duel_policy_path: None,
            fight_back: false,
            hooks: Vec::new(),
            detour_hook: None,
            render_off: false,
            tick_interval: Duration::ZERO,
            max_ticks: 1,
        };
        let opts = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
        let refuels = |c: &MockClient| c.history().iter().filter(|r| r.command == "refuel").count();

        // A ship this low on fuel is refuelled at once.
        client.set_holds_lease(false);
        run_arbiter_daemon_session(
            &mut client,
            &no_connection,
            &cfg,
            &LocalOverlay::default(),
            &opts,
            0,
            EventSignals::new(),
            LeaseHeartbeat::new(),
        )
        .await
        .unwrap();
        let sent = refuels(&client);
        assert!(sent > 0 && client.holds_lease());

        // Nothing would renew it any more.
        let heartbeat = LeaseHeartbeat::new();
        heartbeat.mark_lost();
        let err = run_arbiter_daemon_session(
            &mut client,
            &no_connection,
            &cfg,
            &LocalOverlay::default(),
            &opts,
            0,
            EventSignals::new(),
            heartbeat,
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("writer lease"), "{err:#}");
        assert_eq!(refuels(&client), sent);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Scripted printer that holds one job at a time, finished once somebody has looked `looks` times.
    struct PrinterGame {
        mock: MockClient,
        name: &'static str,
        job: Option<u64>,
        looks: u32,
        started: Vec<u64>,
        collected: Vec<u64>,
        /// Each claim of the writer lease, and each time it was given back.
        leases: Vec<bool>,
    }

    impl GhostClient for PrinterGame {
        async fn call(&mut self, command: &str, arguments: Value) -> Result<Value> {
            match command {
                "list_industry" => {
                    let state = if self.looks == 0 { "ready" } else { "running" };
                    self.looks = self.looks.saturating_sub(1);
                    Ok(json!({"modules": [{
                        "job": self.job.map(|recipe| json!({"recipe_id": recipe, "state": state})),
                        "kind": "printer",
                        "module_id": 11,
                        "name": self.name,
                        "online": true
                    }]}))
                }
                "start_job" => {
                    assert!(self.mock.holds_lease(), "another program could act now");
                    anyhow::ensure!(self.job.is_none(), "the printer still holds a job");
                    let recipe = arguments["recipe_id"].as_u64().unwrap();
                    self.job = Some(recipe);
                    self.started.push(recipe);
                    Ok(json!({"started": true}))
                }
                "collect_output" => {
                    anyhow::ensure!(self.looks == 0, "the job is not finished");
                    self.collected.extend(self.job.take());
                    Ok(json!({"collected": true}))
                }
                _ => self.mock.call(command, arguments).await,
            }
        }

        fn kept_temperature(&mut self) -> Option<&mut Option<gmind_client::KeptReply>> {
            None
        }

        fn since_landing(&self) -> Option<Duration> {
            None
        }

        fn holds_lease(&self) -> bool {
            self.mock.holds_lease()
        }

        async fn try_claim(&mut self, controller_id: &str, ttl_seconds: u32) -> Result<Value> {
            self.leases.push(true);
            self.mock.try_claim(controller_id, ttl_seconds).await
        }

        async fn renew(&mut self, ttl_seconds: u32) -> Result<Value> {
            self.mock.renew(ttl_seconds).await
        }

        async fn release(&mut self) -> Result<()> {
            self.leases.push(false);
            self.mock.release().await
        }

        async fn wait_event(&mut self, names: &[&str], timeout: Duration) -> Result<Option<Value>> {
            self.mock.wait_event(names, timeout).await
        }
    }

    impl PrinterGame {
        /// A ship at rest in the shade whose printer holds a job of recipe `job`.
        fn holding(name: &'static str, job: u64) -> Self {
            let mut mock = MockClient::new();
            mock.set_default(
                "get_ship_state",
                json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
            );
            mock.set_default(
                "get_temperature",
                json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
            );
            mock.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
            mock.set_default(
                "get_vitals",
                json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 900.0}),
            );
            mock.set_default("list_ships", json!({"ships": []}));
            let module = json!({"module_id": 11, "type_name": name, "group_name": "Manufacturing", "online": true});
            mock.set_default("list_modules", json!({"modules": [module]}));
            let (job, looks) = (Some(job), 0);
            Self { mock, name, job, looks, started: Vec::new(), collected: Vec::new(), leases: Vec::new() }
        }

        /// Runs the daemon for `max_ticks` on the stack file in `dir`, and returns how many missions it finished.
        async fn run_daemon(&mut self, dir: &Path, sink: &crate::telemetry::LogSink, max_ticks: u64) -> u64 {
            let cfg = DaemonConfig {
                stack_file: dir.join("stack.toml"),
                control_file: dir.join("daemon.control.json"),
                status_file: dir.join("daemon.status.json"),
                atlas_path: None,
                overlay_path: None,
                duel_policy_path: None,
                fight_back: false,
                hooks: Vec::new(),
                detour_hook: None,
                render_off: false,
                tick_interval: Duration::ZERO,
                max_ticks,
            };
            let options = RunOptions {
                poll_interval: Duration::ZERO,
                log: Some(sink.clone()),
                ..RunOptions::default()
            };
            let overlay = LocalOverlay::default();
            let session = run_arbiter_daemon_session(
                self,
                &no_connection,
                &cfg,
                &overlay,
                &options,
                0,
                EventSignals::new(),
                LeaseHeartbeat::new(),
            );
            session.await.unwrap().stack_runs
        }
    }

    #[tokio::test]
    async fn the_fuel_mission_empties_the_printer_and_prints_two_batches() {
        let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../missions/print-fuel.gmind");
        for name in ["Emergency Printer", "Printer"] {
            // The printer is done with the last job, or still at it.
            for looks in [0, 3] {
                let params = BTreeMap::from([("printer".to_owned(), name.to_owned())]);
                let mission = crate::mission::parse_mission_doc_file(&file, &params).unwrap();
                let mut game = PrinterGame { looks, ..PrinterGame::holding(name, 315) };
                game.try_claim("test", 30).await.unwrap();
                let options = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
                crate::runner::run_mission(&mut game, &mission.steps, &options).await.unwrap();
                assert_eq!((game.collected, game.started), (vec![315, 300, 300], vec![300, 300]), "{name}, {looks}");

                let dir = temp_dir(&format!("fuel_{looks}_{}", name.len()));
                let entry = crate::stack::StackFileEntry {
                    id: "fuel".into(),
                    priority: 2,
                    path: file.display().to_string(),
                    params,
                };
                let stack = crate::stack::StackFile { format: 1, missions: vec![entry] };
                crate::stack::save_stack_file(&dir.join("stack.toml"), &stack).unwrap();
                let sink = crate::telemetry::LogSink::spawn(dir.join("watch.ndjson"), "gmind-daemon").unwrap();
                let mut game = PrinterGame { looks, ..PrinterGame::holding(name, 315) };
                let done = game.run_daemon(&dir, &sink, 200).await;
                assert_eq!((game.collected, game.started), (vec![315, 300, 300], vec![300, 300]), "{name}, {looks}");
                assert_eq!(done, 1, "{name}, {looks}");
                sink.flush();
                let _ = std::fs::remove_dir_all(&dir);
            }
        }
    }

    #[tokio::test]
    async fn craft_goal_counts_only_the_batches_it_started_across_a_restart() {
        // What an earlier mission left in the printer: another recipe, or one of the same kind.
        for (leftover, machine) in [(315, r#""module_id": 11"#), (300, r#""module": "Emergency Printer""#)] {
            let dir = temp_dir(&format!("craft_leftover_{leftover}"));
            let log_path = dir.join("watch.ndjson");
            let stack_path = dir.join("stack.toml");
            let craft_path = dir.join("fuel.json");
            let step = format!(r#"{{"do": "craft", {machine}, "recipe_id": 300, "runs": 5}}"#);
            std::fs::write(&craft_path, format!("[{step}, {step}]")).unwrap();
            crate::stack::save_stack_file(
                &stack_path,
                &crate::stack::StackFile {
                    format: 1,
                    missions: vec![crate::stack::StackFileEntry {
                        id: "fuel".into(),
                        priority: 2,
                        path: craft_path.display().to_string(),
                        params: BTreeMap::new(),
                    }],
                },
            )
            .unwrap();

            // The first session ends while the goal's first batch is still in the printer.
            let mut game = PrinterGame::holding("Emergency Printer", leftover);
            let sink = crate::telemetry::LogSink::spawn(&log_path, "gmind-daemon").unwrap();
            let mut goals_done = 0;
            for max_ticks in [5, 80] {
                goals_done += game.run_daemon(&dir, &sink, max_ticks).await;
            }
            sink.flush();

            assert_eq!(game.collected, [leftover, 300, 300], "leftover {leftover}");
            assert_eq!((game.started, goals_done), (vec![300, 300], 1), "leftover {leftover}");
            let log = std::fs::read_to_string(&log_path).unwrap();
            let records = log.lines().map(|l| serde_json::from_str::<Value>(l).unwrap());
            let crafted: Vec<Value> = records
                .filter(|r| r["name"] == "crafted")
                .map(|r| r["payload"]["recipe_id"].clone())
                .collect();
            assert_eq!(crafted, [leftover, 300, 300], "leftover {leftover}");
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// Ticks the daemon once a second against `game`, with `mission` (if any) on its stack, and
    /// returns the state it saved and the decisions it logged.
    async fn watch_game(
        game: &mut LeapGame,
        tag: &str,
        max_ticks: u64,
        mission: Option<&str>,
    ) -> (ArbiterState, Vec<Value>) {
        watch_game_with(game, tag, max_ticks, mission, None).await
    }

    async fn watch_game_with(
        game: &mut LeapGame,
        tag: &str,
        max_ticks: u64,
        mission: Option<&str>,
        overlay_path: Option<std::path::PathBuf>,
    ) -> (ArbiterState, Vec<Value>) {
        let dir = temp_dir(tag);
        if let Some(steps) = mission {
            put_on_stack(&dir, steps);
        }
        let watched = Box::pin(watch_session(game, &dir, max_ticks, overlay_path)).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        watched
    }

    fn put_on_stack(dir: &Path, mission: &str) {
        put_all_on_stack(dir, &[("flight", mission)]);
    }

    /// Puts missions on the stack by name, the most urgent one first.
    fn put_all_on_stack<M: AsRef<str>>(dir: &Path, missions: &[(&str, M)]) {
        let entry = |(priority, (id, mission)): (u32, &(&str, M))| {
            let path = dir.join(format!("{id}.json"));
            std::fs::write(&path, mission.as_ref()).unwrap();
            let (id, path) = (id.to_string(), path.display().to_string());
            crate::stack::StackFileEntry { id, priority, path, params: BTreeMap::new() }
        };
        let stack = crate::stack::StackFile { format: 1, missions: (1..).zip(missions).map(entry).collect() };
        crate::stack::save_stack_file(&dir.join("stack.toml"), &stack).unwrap();
    }

    /// One session of the daemon that keeps its files in `dir`, with all decisions logged there so far. A file `hook` in
    /// it names a hook.
    async fn watch_session(
        game: &mut LeapGame,
        dir: &Path,
        max_ticks: u64,
        overlay_path: Option<std::path::PathBuf>,
    ) -> Result<(ArbiterState, Vec<Value>)> {
        let cfg = DaemonConfig {
            stack_file: dir.join("stack.toml"),
            control_file: dir.join("daemon.control.json"),
            status_file: dir.join("daemon.status.json"),
            atlas_path: Some(dir.join("atlas.json")),
            overlay_path,
            duel_policy_path: None,
            fight_back: false,
            hooks: std::fs::read_to_string(dir.join("hook")).iter().map(|hook| PluginHook::parse_spec(hook).unwrap()).collect(),
            detour_hook: None,
            render_off: !game.drawing.is_empty(),
            tick_interval: Duration::from_secs(1),
            max_ticks,
        };
        let log_path = dir.join("watch.ndjson");
        let sink = crate::telemetry::LogSink::spawn(&log_path, "gmind-daemon").unwrap();
        let signals = Arc::clone(&game.signals);
        game.mock.set_holds_lease(false);
        let link = game.printer_link();
        let connect = async || Ok(link.clone());
        let elsewhere = LeapGame::new([1.0, 0.0, 0.0], [0.0; 3], 0.0);
        let mut client = LoggingClient::new(std::mem::replace(game, elsewhere), sink.clone());
        let heartbeat = LeaseHeartbeat::new();
        let watched = Arc::clone(&heartbeat);
        // Like the task that renews the lease, and gives it up for a silent owner loop.
        let silence = tokio::spawn(async move {
            while watched.is_alive(Duration::from_secs(DEFAULT_DEADMAN_TIMEOUT_S)) {
                tokio::time::sleep(Duration::from_secs(DAEMON_LEASE_RENEW_S)).await;
            }
        });
        let options = RunOptions {
            external_lease_renewer: true,
            allow_raw_call: true,
            log: Some(sink.clone()),
            ..RunOptions::default()
        };
        let known = cfg.overlay_path.as_deref().map(|path| load_overlay_from(path).unwrap());
        let overlay = known.unwrap_or_default();
        // Boxed, because the futures of a debug build overflow a small stack.
        let session = Box::pin(run_arbiter_daemon_session(
            &mut client,
            &connect,
            &cfg,
            &overlay,
            &options,
            0,
            signals,
            heartbeat,
        ));
        let (looked_dead, ended) = tokio::select! {
            ended = session => (false, ended.map(|_| ())),
            _ = silence => (true, Ok(())),
        };
        *game = client.into_inner();
        assert!(!looked_dead, "the owner loop looked dead");
        sink.flush();
        ended.map(|()| {
            let state = ArbiterState::load(&dir.join("daemon_state.json")).unwrap();
            (state, decisions(&log_path))
        })
    }

    fn decisions(log_path: &Path) -> Vec<Value> {
        let log = std::fs::read_to_string(log_path).unwrap();
        let records = log.lines().map(|line| serde_json::from_str::<Value>(line).unwrap());
        records.filter(|record| record["kind"] == "decision").collect()
    }

    #[tokio::test(start_paused = true)]
    async fn a_step_added_during_a_flight_goes_first_and_the_mission_then_goes_on() {
        let dir = temp_dir("by_hand");
        let entry = |id: &str, priority: u32, point: Vec3| {
            let path = dir.join(format!("{id}.json"));
            std::fs::write(&path, json!([{"do": "travel", "point": point, "gap": 100}]).to_string()).unwrap();
            let (id, path) = (id.to_owned(), path.display().to_string());
            crate::stack::StackFileEntry { id, priority, path, params: BTreeMap::new() }
        };
        let stack = |missions| crate::stack::StackFile { format: 1, missions };
        let (stack_path, far, side) = (dir.join("stack.toml"), [503_000.0, 0.0, 0.0], [500_000.0, 0.0, 2_000.0]);
        let (flight, by_hand) = (entry("flight", 2, far), entry("by-hand", 1, side));
        crate::stack::save_stack_file(&stack_path, &stack(vec![flight.clone()])).unwrap();
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], far, 0.0);
        let both = stack(vec![by_hand, flight]);
        game.then = Some((10.0, Box::new(move || crate::stack::save_stack_file(&stack_path, &both).unwrap())));
        let (_, log) = Box::pin(watch_session(&mut game, &dir, 120, None)).await.unwrap();
        let done: Vec<Value> = named(&log, "mission_done").iter().map(|what| what["goal_id"].clone()).collect();
        assert_eq!(done, ["by-hand", "flight"], "{:?}", game.flown_from);
        assert!(norm(sub(game.position, far)) <= 160.0, "ended at {:?}", game.position);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Hot in sunlight with no cast drive, and a 6 km rock 60 km off that casts the only shade.
    fn game_with_far_shade() -> (LeapGame, Vec3) {
        let rock = [500_000.0, 0.0, 60_000.0];
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], rock, 102.0);
        game.rock = Some((rock, 6_000.0));
        (game, add(rock, scale(normalize(rock).unwrap(), 7_200.0)))
    }

    #[tokio::test(start_paused = true)]
    async fn daemon_escape_turns_leaps_and_lets_go_in_the_shade_it_chose() {
        let (mut game, shade) = game_with_far_shade();
        // Someone has plotted a cast by hand.
        game.call("cast_plot", json!({"x": 9e9, "y": 0.0, "z": 0.0})).await.unwrap();
        watch_game(&mut game, "escape_leap", 90, None).await;
        assert_eq!((game.aborts, game.calls["get_cast_status"]), (1, 2));
        assert_eq!((game.engaged.len(), game.refused_flights), (1, 0));
        assert!(!game.leaping(), "the Leap was never let go");
        let left = norm(sub(shade, game.position));
        assert!(left < 5_000.0, "ended {left:.0} m from the shade");
    }

    #[test]
    fn a_batch_counts_only_for_an_order_of_its_recipe_on_its_machine() {
        let goal = |id: &str, printer: &str| {
            let step = json!([{"do": "craft", "module": printer, "recipe_id": 300, "runs": 5}]).to_string();
            mission_to_active_goal(id, 2, "sha", &crate::step::parse_mission_str(&step).unwrap()).unwrap()
        };
        let goals = vec![goal("small", "Emergency Printer"), goal("big", "Printer")];
        let mut state = ArbiterState { goals, ..ArbiterState::default() };
        let printers = [(1, "Printer"), (2, "Emergency Printer")];
        let modules = printers.map(|(id, name)| json!({"module_id": id, "name": name}));
        let mut slots = parse_industry_slots(&json!({"modules": modules}));
        let mut book = |goal_id: &str, command| {
            let order = CommandProposal {
                priority: 3,
                goal_id: goal_id.to_owned(),
                resource: ResourceSlot::HullMotion,
                command,
                reason: String::new(),
                non_idempotent_op: None,
            };
            book_craft(&mut state, &mut slots, &order, &RunOptions::default());
            let batches = |goal: &mut ActiveGoal| match craft_order(goal) {
                Some(GoalKind::CraftOrder { completed_batches, .. }) => *completed_batches,
                other => panic!("{other:?}"),
            };
            state.goals.iter_mut().map(batches).collect::<Vec<_>>()
        };
        for (goal_id, key) in [("small", "type:emergency printer"), ("big", "type:printer")] {
            book(goal_id, ShipCommand::StartCraft { machine_key: key.into(), recipe_id: 300, runs: 5, keep: Vec::new() });
        }
        let mut collect = |recipe_id| {
            book("small", ShipCommand::CollectCraft { machine_key: "id:1".into(), recipe_id, fit: false })
        };
        assert_eq!(collect(315), [0, 0], "another recipe");
        assert_eq!(collect(300), [0, 1], "the order for the other printer");
    }

    #[tokio::test(start_paused = true)]
    async fn a_batch_counts_for_the_mission_that_started_it() {
        let dir = temp_dir("whose_batch");
        // The one names the printer by its id, the other by its type.
        let entry = |id: &str, priority: u32, batches: usize, printer: Value| {
            let path = dir.join(format!("{id}.json"));
            let mut print = json!({"do": "craft", "recipe_id": 300, "runs": 5});
            print.as_object_mut().unwrap().extend(printer.as_object().unwrap().clone());
            std::fs::write(&path, json!(vec![print; batches]).to_string()).unwrap();
            let (id, path) = (id.to_owned(), path.display().to_string());
            crate::stack::StackFileEntry { id, priority, path, params: BTreeMap::new() }
        };
        let stack = |missions| crate::stack::StackFile { format: 1, missions };
        let stack_path = dir.join("stack.toml");
        let prints = entry("prints", 2, 2, json!({"module": "Printer"}));
        crate::stack::save_stack_file(&stack_path, &stack(vec![prints.clone()])).unwrap();
        let (mut game, _) = game_at_rest();
        game.printer.borrow_mut().job_s = Some(10.0);
        // The more urgent mission is there by the time the first batch is done, and so collects it.
        let both = stack(vec![entry("urgent", 1, 1, json!({"module_id": PRINTER_ID})), prints]);
        game.then = Some((5.0, Box::new(move || crate::stack::save_stack_file(&stack_path, &both).unwrap())));
        let (_, log) = Box::pin(watch_session(&mut game, &dir, 60, None)).await.unwrap();
        let done: Vec<Value> = named(&log, "mission_done").iter().map(|what| what["goal_id"].clone()).collect();
        let printer = game.printer.borrow();
        assert_eq!(done, ["urgent", "prints"], "{:?}", printer.started);
        assert_eq!((printer.started.len(), printer.collected.len()), (3, 3), "{:?}", printer.started);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Print steps for the ship's printer, each for a job of its own.
    fn prints(jobs: usize) -> String {
        json!(vec![json!({"do": "craft", "module_id": PRINTER_ID, "recipe_id": 300, "runs": 5}); jobs]).to_string()
    }

    /// One session of the daemon with a mission that flies and one that prints.
    async fn watch_flight_and_prints(
        game: &mut LeapGame,
        tag: &str,
        max_ticks: u64,
        [flight, prints]: [&str; 2],
    ) -> (ArbiterState, Vec<Value>) {
        let dir = temp_dir(tag);
        put_all_on_stack(&dir, &[("flight", flight), ("prints", prints)]);
        let watched = Box::pin(watch_session(game, &dir, max_ticks, None)).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        watched
    }

    #[tokio::test(start_paused = true)]
    async fn the_printer_goes_on_while_a_step_has_the_ship() {
        let wait = r#"[{"do": "wait", "seconds": 90, "parked_ok": 12}]"#;
        // While the ship is the daemon's and has no charge for a Leap, it starts no job with a neighbour this near.
        let neighbour = ("Neighbour", [501_505.0, 15_000.0, 0.0], [0.0; 3]);
        for (has_no_link, players) in [(false, vec![]), (false, vec![neighbour]), (true, vec![])] {
            let (mut game, _) = game_at_rest();
            (game.players, game.capacitor_mj) = (players, 0.0);
            (game.printer.borrow_mut().job_s, game.printer.borrow_mut().has_no_link) = (Some(10.0), has_no_link);
            let (state, log) = watch_flight_and_prints(&mut game, "print_beside", 100, [wait, &prints(5)]).await;
            let printer = game.printer.borrow();
            // A job takes 1 s to start and 2.5 s to collect. Without a connection for it, all of them wait for the step.
            let expected = if has_no_link { 90.0..165.0 } else { 0.0..70.0 };
            assert!(expected.contains(&printer.started[0]) && expected.contains(&printer.collected[4]), "{printer:?}");
            assert_eq!((state.goals.len(), printer.collected.len()), (0, 5), "{printer:?}");
            let done: Vec<Value> = named(&log, "mission_done").iter().map(|done| done["goal_id"].clone()).collect();
            assert_eq!(done, if has_no_link { ["flight", "prints"] } else { ["prints", "flight"] });
        }
    }

    /// One session of the daemon in which the stack changes from `before` to `after` at `at_s`.
    async fn watch_change(
        game: &mut LeapGame,
        tag: &str,
        at_s: f64,
        before: Vec<(&'static str, String)>,
        after: Vec<(&'static str, String)>,
    ) -> (ArbiterState, Vec<Value>) {
        let dir = temp_dir(tag);
        put_all_on_stack(&dir, &before);
        let same_dir = dir.clone();
        game.then = Some((at_s, Box::new(move || put_all_on_stack(&same_dir, &after))));
        let watched = Box::pin(watch_session(game, &dir, 100, None)).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        watched
    }

    /// The goals that a record of this name was written for, and when.
    fn told(log: &[Value], name: &str) -> Vec<(String, f64)> {
        let since_start_s = |record: &Value| (record["ts_ms"].as_f64().unwrap() - log[0]["ts_ms"].as_f64().unwrap()) / 1e3;
        let records = log.iter().filter(|record| record["name"] == name);
        records.map(|r| (r["payload"]["goal_id"].as_str().unwrap().to_owned(), since_start_s(r))).collect()
    }

    /// A stack file that missions are put on without a priority, and the daemon's list of goals that follows it.
    struct SharedStack {
        dir: std::path::PathBuf,
        watch: StackWatch,
        state: ArbiterState,
        status: DaemonStatus,
    }

    impl SharedStack {
        const FLIGHT: &str = r#"[{"do": "undock"}, {"do": "wait", "seconds": 9}, {"do": "shade"}]"#;
        const ROUND: &str = r#"[{"do": "undock"}, {"do": "wreck_round", "repeat": true}]"#;

        fn new(tag: &str) -> Self {
            let dir = temp_dir(tag);
            crate::stack::save_stack_file(&dir.join("stack.toml"), &crate::stack::StackFile::default()).unwrap();
            let watch = StackWatch { path: dir.join("stack.toml"), ..StackWatch::default() };
            let status = DaemonStatus { solar_system_id: Some(5), ..DaemonStatus::for_current_process("", 0, None) };
            Self { dir, watch, state: ArbiterState::default(), status }
        }

        fn saved(&mut self) -> crate::stack::SavedWork {
            self.state.save(&self.dir.join("daemon_state.json")).unwrap();
            crate::daemon::write_daemon_status(&self.dir.join("status.json"), &self.status);
            crate::stack::SavedWork::load(&self.dir.join("status.json")).unwrap()
        }

        /// Puts a mission on the stack, and lets the daemon take that up. Returns what is on it then.
        fn add(&mut self, id: &str, mission: &str) -> Vec<(String, u32)> {
            std::fs::write(self.dir.join(format!("{id}.json")), mission).unwrap();
            self.add_file(id, &format!("{id}.json"))
        }

        fn add_file(&mut self, id: &str, file: &str) -> Vec<(String, u32)> {
            let (path, saved) = (self.watch.path.clone(), self.saved());
            let mut stack = crate::stack::load_stack_file(&path).unwrap();
            let entry =
                crate::stack::StackFileEntry { id: id.into(), priority: 0, path: file.into(), params: BTreeMap::new() };
            stack.share(entry, |entry| saved.progress(&path, entry)).unwrap();
            crate::stack::save_stack_file(&path, &stack).unwrap();
            let state_path = self.dir.join("daemon_state.json");
            let options = RunOptions::default();
            self.watch.follow(&mut self.state, &state_path, &mut HashMap::new(), &mut self.status, None, &options);
            stack.missions.into_iter().map(|entry| (entry.id, entry.priority)).collect()
        }

        fn end(&mut self, id: &str) {
            let idx = self.state.goals.iter().position(|goal| goal.id == id).unwrap();
            retire(&mut self.state, idx, &mut self.status, &RunOptions::default());
        }

        /// What each mission on the stack does now, how many steps it has left, and when it is due.
        fn list(&mut self) -> Vec<(String, crate::stack::StackedState, usize, Option<u64>)> {
            let (path, saved) = (self.watch.path.clone(), self.saved());
            let stack = crate::stack::load_stack_file(&path).unwrap();
            let progress = stack.missions.iter().map(|entry| saved.progress(&path, entry).unwrap());
            progress.map(|p| (p.id, p.state, p.steps_left.len(), p.due_ms)).collect()
        }
    }

    #[test]
    fn one_flight_at_a_time_shares_the_stack_with_the_missions_for_the_machines() {
        use crate::stack::StackedState::{Ended, Flies, Machines};
        let is = |list: &[(&str, u32)]| list.iter().map(|(id, p)| ((*id).to_owned(), *p)).collect::<Vec<_>>();
        let mut stack = SharedStack::new("share");
        let print = prints(4);
        assert_eq!(stack.add("print-1", &print), is(&[("print-1", 2)]));
        assert_eq!(stack.add("fly-1", SharedStack::FLIGHT), is(&[("fly-1", 1), ("print-1", 2)]));
        assert_eq!(stack.add("print-2", &print), is(&[("fly-1", 1), ("print-1", 2), ("print-2", 3)]));
        for (id, done) in [("fly-1", 1), ("print-1", 3)] {
            let goal = stack.state.goals.iter_mut().find(|goal| goal.id == id).unwrap();
            let GoalKind::Sequence { cursor, .. } = &mut goal.goal else { panic!("{goal:?}") };
            *cursor = done;
        }
        let flight = ("fly-1".to_owned(), Flies, 2, None);
        let machines = [("print-1".to_owned(), Machines, 1, None), ("print-2".to_owned(), Machines, 4, None)];
        assert_eq!(stack.list(), [&[flight], &machines[..]].concat());

        // The next flight takes the place of the first, and the prints go on where they were.
        assert_eq!(stack.add("fly-2", SharedStack::FLIGHT), is(&[("fly-2", 1), ("print-1", 2), ("print-2", 3)]));
        assert_eq!(stack.list(), [&[("fly-2".to_owned(), Flies, 3, None)], &machines[..]].concat());
        // What has ended goes, also when its file is gone.
        stack.end("print-1");
        stack.end("fly-2");
        std::fs::remove_file(stack.dir.join("print-1.json")).unwrap();
        assert_eq!(stack.list()[1], ("print-1".to_owned(), Ended, 0, None));
        assert_eq!(stack.add("print-3", &print), is(&[("print-2", 3), ("print-3", 4)]));
        // The same id again takes its own place.
        assert_eq!(stack.add("print-2", &prints(2)), is(&[("print-2", 3), ("print-3", 4)]));
        assert_eq!(stack.add_file("print-3", "fly-1.json"), is(&[("print-3", 1), ("print-2", 3)]));
        assert_eq!(stack.add("print-3", &print), is(&[("print-2", 3), ("print-3", 4)]));
        assert_eq!(stack.add("print-2", SharedStack::FLIGHT), is(&[("print-2", 1), ("print-3", 4)]));
        std::fs::remove_file(stack.dir.join("print-3.json")).unwrap();
        let (path, saved) = (stack.watch.path.clone(), stack.saved());
        let entries = crate::stack::load_stack_file(&path).unwrap().missions;
        let error = saved.progress(&path, &entries[1]).unwrap_err();
        assert!(format!("{error:#}").contains("print-3"), "one that has not ended needs its file: {error:#}");
        let _ = std::fs::remove_dir_all(&stack.dir);
    }

    #[test]
    fn a_round_that_repeats_joins_the_flights_and_wants_the_ship_only_when_it_is_due() {
        use crate::stack::StackedState::{Flies, Rests};
        let is = |list: &[(&str, u32)]| list.iter().map(|(id, p)| ((*id).to_owned(), *p)).collect::<Vec<_>>();
        let mut stack = SharedStack::new("share_round");
        stack.add("fly-1", SharedStack::FLIGHT);
        assert_eq!(stack.add("round-1", SharedStack::ROUND), is(&[("fly-1", 1), ("round-1", 2)]));
        assert_eq!(stack.list()[1], ("round-1".to_owned(), Flies, 2, None));
        stack.add("print", &prints(1));
        for (due_ms, solar_system_id, state) in
            [(now_ms() + 60_000, 5, Rests), (now_ms() - 60_000, 5, Flies), (now_ms() - 60_000, 6, Rests)]
        {
            let goal = stack.state.goals.iter_mut().find(|goal| goal.id == "round-1").unwrap();
            let GoalKind::Sequence { cursor, steps } = &mut goal.goal else { panic!("{goal:?}") };
            let GoalKind::DelegatedStep { next, .. } = &mut steps[1] else { panic!("{steps:?}") };
            (*cursor, *next) = (1, Some(NextRound { due_ms, solar_system_id, ..NextRound::default() }));
            let due_ms = (state == Rests).then_some(due_ms);
            assert_eq!(stack.list()[1], ("round-1".to_owned(), state, 1, due_ms));
        }
        // A flight leaves the round where it is, and another round takes its place.
        assert_eq!(stack.add("fly-2", SharedStack::FLIGHT), is(&[("fly-2", 1), ("round-1", 2), ("print", 3)]));
        // One that was put behind the others on purpose flies after the new one.
        let path = stack.watch.path.clone();
        let mut ordered = crate::stack::load_stack_file(&path).unwrap();
        ordered.missions.push(crate::stack::StackFileEntry { id: "last".into(), priority: 9, ..ordered.missions[0].clone() });
        crate::stack::save_stack_file(&path, &ordered).unwrap();
        let expected = [("fly-3", 1), ("round-1", 2), ("print", 3), ("last", 9)];
        assert_eq!(stack.add("fly-3", SharedStack::FLIGHT), is(&expected));
        ordered.missions.pop();
        crate::stack::save_stack_file(&path, &ordered).unwrap();
        assert_eq!(stack.add("round-2", SharedStack::ROUND), is(&[("fly-2", 1), ("round-2", 2), ("print", 3)]));
        let _ = std::fs::remove_dir_all(&stack.dir);
    }

    #[tokio::test(start_paused = true)]
    async fn prints_that_come_or_go_while_a_step_has_the_ship_count_at_once() {
        let flight = || ("flight", r#"[{"do": "wait", "seconds": 90, "parked_ok": 12}]"#.to_string());
        let jobs = |jobs| ("prints", prints(jobs));
        for (tag, before, after, orders) in [
            ("print_comes", vec![flight()], vec![flight(), jobs(2)], (2, 2)),
            ("more_come", vec![flight(), jobs(1)], vec![flight(), ("more", prints(1))], (2, 2)),
            // The job in the printer at that time is left there.
            ("print_goes", vec![flight(), jobs(20)], vec![flight()], (2, 1)),
            ("flight_goes", vec![flight(), jobs(5)], vec![jobs(5)], (5, 5)),
        ] {
            let (mut game, _) = game_at_rest();
            game.printer.borrow_mut().job_s = Some(10.0);
            let (state, log) = watch_change(&mut game, tag, 20.0, before, after).await;
            let printer = game.printer.borrow();
            assert_eq!((printer.started.len(), printer.collected.len()), orders, "{tag}: {printer:?}");
            assert!(state.goals.is_empty(), "{tag}: {:?}", state.goals);
            let (done, removed) = (told(&log, "mission_done"), told(&log, "goal_removed"));
            let is_at = |what: &[(String, f64)], expected: &[(&str, std::ops::Range<f64>)]| {
                what.len() == expected.len()
                    && what.iter().zip(expected).all(|((id, at), (goal, when))| id == goal && when.contains(at))
            };
            let (is_done, is_removed) = match tag {
                "print_comes" => (is_at(&done, &[("prints", 40.0..55.0), ("flight", 89.0..95.0)]), removed.is_empty()),
                "more_come" => {
                    let expected = [("prints", 10.0..18.0), ("more", 30.0..40.0), ("flight", 89.0..95.0)];
                    (is_at(&done, &expected), removed.is_empty())
                }
                "print_goes" => (is_at(&done, &[("flight", 89.0..95.0)]), is_at(&removed, &[("prints", 19.0..23.0)])),
                _ => (is_at(&done, &[("prints", 65.0..75.0)]), is_at(&removed, &[("flight", 19.0..25.0)])),
            };
            assert!(is_done && is_removed, "{tag}: done {done:?}, removed {removed:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_mission_replaced_during_its_step_begins_with_its_first_step_after_that() {
        let (mut game, there) = game_at_rest();
        game.printer.borrow_mut().job_s = Some(5.0);
        let flight = |step: Value| ("flight", json!([step]).to_string());
        let before = vec![flight(json!({"do": "wait", "seconds": 30, "parked_ok": 12}))];
        let after = vec![flight(json!({"do": "travel", "point": there, "gap": 100.0})), ("prints", prints(1))];
        let (_, log) = watch_change(&mut game, "replaced", 10.0, before, after).await;
        assert!(game.flown_from.first().is_some_and(|(at_s, _)| *at_s > 30.0), "{:?}", game.flown_from);
        assert!(norm(sub(game.position, there)) <= 160.0, "ended at {:?}", game.position);
        let done: Vec<String> = told(&log, "mission_done").into_iter().map(|(goal, _)| goal).collect();
        assert_eq!(done, ["prints", "flight"]);
    }

    #[tokio::test(start_paused = true)]
    async fn a_mission_that_takes_the_place_of_a_failing_one_has_all_its_attempts() {
        let (mut game, _) = game_at_rest();
        game.printer.borrow_mut().job_s = Some(5.0);
        for _ in 0..20 {
            game.mock.push_error("set_module_online", GameError::new(-32000, "game_error", "module busy"));
        }
        let switch = |online: bool| {
            ("flight", json!([{"do": "set_module_online", "module": "Leap", "online": online}]).to_string())
        };
        let after = vec![switch(true), ("prints", prints(1))];
        let (_, log) = watch_change(&mut game, "replaced_failing", 3.0, vec![switch(false)], after).await;
        let changed_s = told(&log, "goal_removed")[0].1;
        let (before, after): (Vec<_>, Vec<_>) =
            told(&log, "goal_error").into_iter().partition(|(_, at_s)| *at_s < changed_s);
        assert!((1..5).contains(&before.len()) && after.len() == 5, "before {before:?}, after {after:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn an_order_that_waits_for_the_end_of_a_leap_goes_with_its_mission() {
        let (gate, far) = ([500_000.0, 0.0, 0.0], [600_000.0, 0.0, 0.0]);
        let jump = || ("flight", r#"[{"do": "jump", "gate_to": "SYS-B"}]"#.to_string());
        let print = |id: &'static str| (id, prints(20));
        let mut drop_at_s = f64::INFINITY;
        for is_dropped in [false, true] {
            let mut game = LeapGame::new(far, gate, 0.0);
            game.gate = Some((gate, 18_200.0));
            // The first job is collected as the Leap begins, so the order for the second has to wait.
            game.printer.borrow_mut().job_s = Some(1.0);
            let all = vec![jump(), print("prints"), print("others")];
            let (_, log) = watch_change(&mut game, "drop_in_leap", drop_at_s, all, vec![jump(), print("others")]).await;
            let (from_s, to_s) = (game.engaged[0].0, game.released[0].0);
            let mut started = told(&log, "craft_started");
            started.retain(|(goal, at_s)| goal == "prints" && *at_s > from_s);
            assert_eq!(started.is_empty(), is_dropped, "{started:?}, Leap from {from_s} to {to_s} s");
            drop_at_s = (from_s + to_s) / 2.0;
        }
    }

    #[cfg(unix)]
    #[tokio::test(start_paused = true)]
    async fn the_hooks_are_told_of_each_finished_mission_once() {
        let dir = temp_dir("hook");
        let told = dir.join("told");
        std::fs::write(dir.join("hook"), format!("stack_complete=tee -a {}", told.display())).unwrap();
        put_all_on_stack(&dir, &[("flight", r#"[{"do": "wait", "seconds": 40, "parked_ok": 12}]"#), ("prints", &prints(1))]);
        let (mut game, _) = game_at_rest();
        game.printer.borrow_mut().job_s = Some(10.0);
        Box::pin(watch_session(&mut game, &dir, 50, None)).await.unwrap();
        let told = std::fs::read_to_string(&told).unwrap();
        let goals: Vec<_> = told.split("\"goal_id\":\"").skip(1).map(|rest| rest.split('"').next().unwrap()).collect();
        assert_eq!(goals, ["prints", "flight"], "{told}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test(start_paused = true)]
    async fn a_print_to_be_fitted_is_collected_between_two_steps() {
        let wait = json!({"do": "wait", "seconds": 30, "parked_ok": 12});
        let flight = json!([wait, wait]).to_string();
        for (fit, collected_s, fitted) in [(false, 15.0..25.0, vec![]), (true, 30.0..40.0, vec![json!(7)])] {
            let (mut game, _) = game_at_rest();
            game.printer.borrow_mut().job_s = Some(7.0);
            // This one is another's, so it is collected at once and stays in the hold.
            game.call("start_job", json!({"module_id": PRINTER_ID, "recipe_id": 1})).await.unwrap();
            for (command, reply) in [
                ("list_cargo", json!({"items": [{"item_id": 7, "type_name": "Railgun", "quantity": 1}]})),
                ("show_info", json!({"attributes": []})),
                ("list_fit_spots", json!({"spots": [{"section_id": 1, "level": 0, "rotation": 0, "x": 2, "y": 3}]})),
                ("install_module", json!({"installed": true})),
            ] {
                game.mock.set_default(command, reply);
            }
            let print = json!([{"do": "craft", "module_id": PRINTER_ID, "recipe_id": 300, "fit": fit}]).to_string();
            let (state, _) = watch_flight_and_prints(&mut game, "print_to_fit", 100, [&flight, &print]).await;
            assert!(state.goals.is_empty(), "{:?}", state.goals);
            let printer = game.printer.borrow();
            assert!(printer.collected[0] < 15.0 && collected_s.contains(&printer.collected[1]), "{printer:?}");
            let calls = game.mock.history().iter().filter(|call| call.command == "install_module");
            assert_eq!(calls.map(|call| call.arguments["item_id"].clone()).collect::<Vec<_>>(), fitted);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn no_order_to_a_printer_goes_out_during_a_leap_of_a_step_or_once_the_ship_is_attacked() {
        let (gate, far) = ([500_000.0, 0.0, 0.0], [600_000.0, 0.0, 0.0]);
        let jump = r#"[{"do": "jump", "gate_to": "SYS-B"}]"#;
        let cast = r#"[{"do": "cast", "point": [82e9, 0.0, 0.0], "refuel": false}]"#;
        for (tag, flight, hits, orders) in
            [("jump", jump, vec![], 13), ("cast", cast, vec![], 10), ("hit", cast, vec![(6.0, 5.0)], 3)]
        {
            let mut game = LeapGame::new(far, gate, 0.0);
            game.gate = Some((gate, 18_200.0));
            game.printer.borrow_mut().job_s = Some(2.0);
            game.raiders = vec![("Raider", [605_000.0, 0.0, 0.0], [0.0; 3])];
            game.hits = hits.clone();
            watch_flight_and_prints(&mut game, tag, 30, [flight, &prints(20)]).await;
            let quiet = match (game.engaged.first(), hits.first()) {
                (Some((engaged_s, _)), _) => *engaged_s..game.released[0].0,
                (_, Some((hit_s, _))) => *hit_s..game.landed_s,
                _ => 0.0..0.0,
            };
            let printer = game.printer.borrow();
            let sent: Vec<f64> = printer.started.iter().chain(&printer.collected).copied().collect();
            assert!(!sent.iter().any(|at| quiet.contains(at)), "{tag}: {sent:?}, but quiet in {quiet:?}");
            let ends_s = game.jumped_s.unwrap_or(game.landed_s);
            assert_eq!(sent.iter().filter(|at| **at < ends_s).count(), orders, "{tag}: {sent:?} until {ends_s}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn an_order_the_game_refuses_beside_a_step_is_tried_again_and_ends_its_mission_only_between_steps() {
        let wait = r#"{"do": "wait", "seconds": 40, "parked_ok": 12}"#;
        let flight = format!("[{}]", [wait; 5].join(", "));
        type Lacks = fn(usize) -> bool;
        let cases: [(Lacks, [usize; 3], &[u64]); 3] = [
            // Two orders beside the first step, one after it and one beside the second.
            (|before| before < 4, [3, 0, 2], &[1]),
            (|_| true, [4, 1, 1], &[1, 2]),
            // The fourth starts a job, so the count of failed attempts starts over.
            (|before| before < 6 && before != 3, [3, 0, 2], &[1, 1]),
        ];
        for (lacks, ends, attempts) in cases {
            let (mut game, _) = game_at_rest();
            (game.printer.borrow_mut().job_s, game.printer.borrow_mut().lacks) = (Some(10.0), Some(lacks));
            let (_, log) = watch_flight_and_prints(&mut game, "print_later", 30, [&flight, &prints(2)]).await;
            let names = ["craft_refused", "goal_failed", "mission_done"];
            let printer = game.printer.borrow();
            assert_eq!(names.map(|name| named(&log, name).len()), ends, "{printer:?}");
            assert_eq!(printer.collected.len(), if ends[1] == 0 { 2 } else { 0 }, "{printer:?}");
            let errors = named(&log, "goal_error");
            assert_eq!(errors.iter().filter_map(|error| error["attempt"].as_u64()).collect::<Vec<_>>(), attempts);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn the_printer_goes_on_beside_the_next_step_after_an_attack() {
        let cast = json!({"do": "cast", "point": [82e9, 0.0, 0.0], "refuel": false});
        let flight = json!([cast, {"do": "wait", "seconds": 60, "parked_ok": 12}]).to_string();
        let mut game = LeapGame::new([600_000.0, 0.0, 0.0], [500_000.0, 0.0, 0.0], 0.0);
        (game.printer.borrow_mut().job_s, game.hits) = (Some(10.0), vec![(6.0, 5.0)]);
        let (_, log) = watch_flight_and_prints(&mut game, "print_after_hit", 30, [&flight, &prints(4)]).await;
        let done: Vec<Value> = named(&log, "mission_done").iter().map(|done| done["goal_id"].clone()).collect();
        assert_eq!(done, ["prints", "flight"], "{:?} landed at {} s", game.printer.borrow(), game.landed_s);
    }

    #[tokio::test(start_paused = true)]
    async fn an_order_to_the_printer_that_is_out_when_a_step_ends_counts_once() {
        for seconds in (0..32).map(|halves| f64::from(halves) / 2.0) {
            let (mut game, _) = game_at_rest();
            game.printer.borrow_mut().job_s = Some(10.0);
            let wait = json!([{"do": "wait", "seconds": seconds, "parked_ok": 12}]).to_string();
            let (state, log) = watch_flight_and_prints(&mut game, "print_ends", 40, [&wait, &prints(2)]).await;
            let printer = game.printer.borrow();
            let refused = ["craft_refused", "goal_error"].map(|name| named(&log, name).len());
            assert_eq!((printer.started.len(), printer.collected.len(), refused), (2, 2, [0, 0]), "{seconds} s: {printer:?}");
            assert_eq!((state.goals.len(), named(&log, "crafted").len()), (0, 2), "{seconds} s");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_step_that_works_the_printer_itself_has_it_alone() {
        let (mut game, _) = game_at_rest();
        game.printer.borrow_mut().job_s = Some(10.0);
        let modules = json!([{"module_id": PRINTER_ID, "name": "Printer", "type_name": "Printer", "online": true}]);
        game.mock.set_default("list_modules", json!({"modules": modules}));
        let own = prints(1).replace('}', r#", "parked_ok": 12}"#);
        let (_, log) = watch_flight_and_prints(&mut game, "print_itself", 60, [&own, &prints(2)]).await;
        let printer = game.printer.borrow();
        assert_eq!((printer.collected.len(), named(&log, "goal_error")), (3, vec![]), "{printer:?}");
        assert_eq!(named(&log, "mission_done").len(), 2);
        // The step collects what it made, which takes long enough for a record of its own, before the other
        // mission gives its first order.
        let first = |name: &str| log.iter().position(|line| line["name"] == name);
        assert!(first("slow_answer") < first("craft_started"), "{printer:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_mission_that_waits_for_the_ship_prints_first_but_flies_only_after_the_other() {
        let (mut game, there) = game_at_rest();
        game.printer.borrow_mut().job_s = Some(10.0);
        let wait = r#"[{"do": "wait", "seconds": 60, "parked_ok": 12}]"#;
        let mut steps: Vec<Value> = serde_json::from_str(&prints(1)).unwrap();
        steps.extend([json!({"do": "travel", "point": there, "gap": 100.0}), steps[0].clone()]);
        let (_, log) = watch_flight_and_prints(&mut game, "print_then_fly", 140, [wait, &json!(steps).to_string()]).await;
        let printer = game.printer.borrow();
        let (printed_s, flies_s) = (printer.collected[0], game.flown_from[0].0);
        assert!(printed_s < 15.0 && 60.0 < flies_s && flies_s < printer.started[1], "{printer:?}, flies at {flies_s} s");
        assert_eq!(named(&log, "mission_done").len(), 2);
    }

    #[tokio::test(start_paused = true)]
    async fn the_emergency_printer_is_left_alone_beside_a_step_while_fuel_runs_short() {
        let dir = temp_dir("fuel_first");
        let overlay = dir.join("overlay.toml");
        let policy = "home_system_id = 30000009\nreturn_casts_from_away = 4\nper_cast_fuel_kg = 170.0\n";
        std::fs::write(&overlay, format!("[fuel]\n{policy}")).unwrap();
        let (mut game, _) = game_at_rest();
        (game.printer.borrow_mut().job_s, game.printer.borrow_mut().is_for_emergencies) = (Some(10.0), true);
        game.fuel_kg = 350.0;
        game.mock.set_default("list_cargo", json!({"items": [
            {"type_name": "D-Fuel", "type_id": 98667, "is_fuel": true, "quantity": 100.0},
            {"type_name": "Oxidiser", "type_id": 98215, "quantity": 45.0},
            {"type_name": "Organics", "type_id": 96697, "quantity": 600.0},
        ]}));
        let wait = r#"[{"do": "wait", "seconds": 60, "parked_ok": 12}]"#;
        put_all_on_stack(&dir, &[("flight", wait), ("prints", &prints(4))]);
        let (_, log) = Box::pin(watch_session(&mut game, &dir, 60, Some(overlay))).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let started: Vec<Value> = named(&log, "craft_started").iter().map(|job| job["goal_id"].clone()).collect();
        assert_eq!(started[..2], ["P1:fuel_print", "prints"]);
        let printer = game.printer.borrow();
        assert!(printer.started[0] < 5.0 && printer.started[1] > 60.0, "{printer:?}");
        assert_eq!(named(&log, "goal_error"), Vec::<Value>::new());
    }

    #[tokio::test(start_paused = true)]
    async fn no_order_to_a_printer_goes_out_while_the_daemon_flies_a_leap() {
        let (mut game, shade) = game_with_far_shade();
        game.printer.borrow_mut().job_s = Some(2.0);
        let print = json!({"do": "craft", "module_id": PRINTER_ID, "recipe_id": 300, "runs": 5});
        let mission = json!([print, print, print, print, print, print, print, print, print, print]).to_string();
        watch_game(&mut game, "print_and_leap", 120, Some(&mission)).await;
        let (turns_s, engaged_s, released_s) = (game.flown_from[0].0, game.engaged[0].0, game.released[0].0);
        let printer = game.printer.borrow();
        let mut orders = printer.started.iter().chain(&printer.collected);
        assert!(orders.all(|at_s| !(turns_s..released_s).contains(at_s)), "{orders:?} between {turns_s} and {released_s} s");
        assert!(engaged_s - turns_s < 4.0, "turns at {turns_s} s, Leap at {engaged_s} s");
        assert_eq!(printer.collected.len(), 10, "the printer goes on after the Leap");
        assert!(norm(sub(shade, game.position)) < 5_000.0, "ended at {:?}", game.position);
    }

    #[tokio::test(start_paused = true)]
    async fn an_escape_finds_the_shade_of_what_it_first_saw_at_the_speed_of_a_leap() {
        for speed_mps in [500.0, 2_000.0, 6_000.0] {
            let mut game = LeapGame::with_small_rock();
            (game.velocity, game.reply_gap_s) = ([0.0, 0.0, speed_mps], 0.02);
            // It comes to rest beside the rock, whose outline the game may tell.
            game.position = [499_000.0, 0.0, 2_000.0 - 3.7 * speed_mps];
            game.rock_hull = game.rock_hull.filter(|_| speed_mps > 1_000.0);
            let (_, log) = watch_game(&mut game, "seen_fast", 120, None).await;
            assert!(game.shaded(), "{speed_mps} m/s: {:?} {:?}", game.position, game.flown_from);
            assert_eq!(named(&log, "no_shade").len(), 0, "{speed_mps} m/s");
            // Not for every correction of the place.
            assert!(game.flown_from.len() <= 3, "{speed_mps} m/s: {:?}", game.flown_from);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_flight_into_a_small_shade_is_not_given_up_before_the_ship_stands() {
        for start_m in 0..8 {
            let mut game = LeapGame::with_small_rock();
            game.arrives_mps = 27.0;
            game.position[2] = 10.0 * f64::from(start_m);
            let (_, log) = watch_game(&mut game, "small_shade", 90, None).await;
            assert!(game.shaded(), "{start_m}: {:?}", game.position);
            assert_eq!(named(&log, "no_shade").len(), 0, "{start_m}: {:?}", game.flown_from);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn an_escape_goes_on_to_the_next_shade_when_it_finds_no_way_to_one() {
        let mut game = LeapGame::with_small_rock();
        game.wall = |from, to| (from[2] < 1_000.0) != (to[2] < 1_000.0);
        game.others = vec![("rock-2", [500_000.0, 0.0, -6_000.0], 60.0)];
        let (_, log) = watch_game(&mut game, "blocked_shade", 200, None).await;
        assert_eq!(named(&log, "no_shade").len(), 1, "{:?}", game.flown_from);
        assert!(game.shaded(), "{:?} {:?}", game.position, game.flown_from);
    }

    #[tokio::test(start_paused = true)]
    async fn an_escape_ends_in_the_sun_only_when_there_is_no_shade_away_from_those_it_left() {
        let beside = |name, y: f64| (name, [503_000.0, y, 0.0], [0.0; 3]);
        // The shade of a large rock reaches far beyond those beside it.
        for (tag, radius_m, hits) in [
            ("no_shade_at_all", 1.0, vec![]),
            ("hit_without_shade", 1.0, vec![(1.0, 16.0)]),
            ("shade_beside_them", 1_000.0, vec![]),
        ] {
            let mut game = LeapGame::new([501_100.0, 0.0, 0.0], [0.0; 3], 0.0);
            (game.rock, game.sunny_k) = (Some(([500_000.0, 0.0, 0.0], radius_m)), 300.0);
            game.players = vec![beside("First", 0.0), beside("Second", 500.0), beside("Third", 1_000.0)];
            game.hits = hits;
            let (_, log) = watch_game(&mut game, tag, 150, None).await;
            let modes = named(&log, "mode");
            let modes: Vec<_> = modes.iter().map(|mode| mode["to"].as_str().unwrap()).collect();
            assert_eq!(modes, ["Rest", "Escape", "Rest"], "{tag}: {:?}", game.flown_from);
            assert_eq!(game.shaded(), radius_m > 1.0, "{tag}: {:?}", game.position);
            assert!(norm(sub(game.position, [503_000.0, 0.0, 0.0])) > 25_000.0, "{tag}: {:?}", game.position);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn an_escape_flies_straight_to_the_shade_of_the_outline_a_body_has() {
        // The outline is beside the centre, or too thin for a ship, which then goes to the next body.
        for (tag, outline) in [("beside", ([0.0, 300.0, 0.0], 60.0)), ("thin", ([0.0, 30.0, 0.0], 5.0))] {
            let mut game = LeapGame::with_small_rock();
            game.rock_hull = Some(outline);
            game.others = vec![("rock-2", [500_000.0, 0.0, -6_000.0], 60.0)];
            watch_game(&mut game, tag, 200, None).await;
            assert!(game.shaded(), "{tag}: {:?}", game.position);
            assert_eq!(game.flown_from.len(), 1, "{tag}: {:?}", game.flown_from);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn an_escape_goes_on_from_a_place_that_is_in_the_sun_after_all() {
        // Another rock, or a place where the ship once rested in the cold.
        let (centre, cold) = ([500_000.0, 0.0, -6_000.0], [500_148.0, 0.0, -6_000.0]);
        for (tag, id) in [("next_rock", "rock-2"), ("last_cold_place", "hidden")] {
            let mut game = LeapGame::with_deceptive_rock();
            game.others = vec![(id, centre, 60.0)];
            let dir = temp_dir(tag);
            if id == "hidden" {
                let mut atlas = Atlas::default();
                let shade = json!({"point": cold, "external_k": 2.7, "verified_ms": 1});
                let shade = serde_json::from_value(shade).unwrap();
                atlas.system_mut(game.system_id()).record_verified_shade(shade);
                atlas.save(&dir.join("atlas.json")).unwrap();
            }
            let (_, log) = Box::pin(watch_session(&mut game, &dir, 200, None)).await.unwrap();
            let tried = named(&log, "no_shade");
            assert!(game.shaded(), "{tag}: {:?} {tried:?}", game.position);
            assert_eq!(tried.len(), 1, "{tag}: {tried:?}");
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn in_shade_the_ship_knows_how_hot_the_sun_outside_is_even_after_a_restart() {
        let dir = temp_dir("sunlight");
        let mut game = LeapGame::with_small_rock();
        for start in ["in the sun", "in shade"] {
            let (_, log) = Box::pin(watch_session(&mut game, &dir, 60, None)).await.unwrap();
            let states = named(&log, "psf_snapshot");
            let state = &states.last().unwrap()["state"];
            assert_eq!(state["external_k"], 2.7, "started {start}");
            let sunlit_k = state["sunlit_external_k"].as_f64().unwrap();
            assert!((sunlit_k - game.sun_k).abs() < 1.0, "started {start}: {sunlit_k}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test(start_paused = true)]
    async fn a_shade_goal_goes_on_from_a_place_that_is_in_the_sun_after_all() {
        for (tag, mut game, tried) in [("small", LeapGame::with_small_rock(), 0), ("next", LeapGame::with_deceptive_rock(), 1)] {
            game.sunny_k = 200.0;
            if tried > 0 {
                game.others = vec![("rock-2", [500_000.0, 0.0, -6_000.0], 60.0)];
            }
            let (_, log) = watch_game(&mut game, tag, 200, Some(r#"[{"do": "shade"}]"#)).await;
            assert_eq!(named(&log, "mission_done").len(), 1, "{tag}: {:?}", named(&log, "arbiter"));
            assert!(game.shaded(), "{tag}: {:?}", game.position);
            assert_eq!(named(&log, "no_shade").len(), tried, "{tag}: {:?}", game.flown_from);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_that_found_no_shade_casts_away_when_the_next_one_is_far() {
        // It has more injuries than a goal may cast with.
        for (tag, next_m, casts) in [("near", 3_000.0, 0), ("far", -5_000.0, 1)] {
            let mut game = LeapGame::with_deceptive_rock();
            game.fit_cast_gear();
            game.mock.set_default("get_shell_status", json!({"shell_points": 65.0, "shell_points_cap": 100.0}));
            game.others = vec![("rock-2", [500_000.0, 0.0, next_m], 60.0)];
            let (_, log) = watch_game(&mut game, tag, 150, None).await;
            assert_eq!(named(&log, "no_shade").len(), 1, "{tag}");
            assert_eq!(game.casts.len(), casts, "{tag}: {:?}", named(&log, "arbiter"));
            assert!(game.shaded(), "{tag}: {:?}", game.position);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn an_escape_from_company_ends_in_shade_unless_a_goal_flies_on() {
        // The ship leaves the shade of one rock, and is in the sun when they are out of reach.
        let (rock, other) = ([500_000.0, 0.0, 68_000.0], [500_000.0, 0.0, 0.0]);
        let beside = |name, y: f64| (name, [503_000.0, y, 0.0], [0.0; 3]);
        let goal = r#"[{"do": "wait", "seconds": 40, "parked_ok": 12}]"#;
        for (tag, mission, ends) in [
            ("no_goal", None, (vec!["Rest", "Escape", "Rest"], true)),
            ("goal", Some(goal), (vec!["Rest", "Escape", "Mission", "Rest"], false)),
            // This one has flown its round before they come, and the next is not due yet.
            ("next_round", Some(ROUNDS), (vec!["Rest", "Mission", "Rest", "Rest", "Escape", "Rest"], true)),
        ] {
            let mut game = LeapGame::new([501_100.0, 0.0, 0.0], [0.0; 3], 0.0);
            (game.rock, game.others) = (Some((rock, 1_000.0)), vec![("rock-2", other, 1_000.0)]);
            game.sunny_k = 300.0;
            let dir = temp_dir(tag);
            mission.inspect(|steps| put_on_stack(&dir, steps));
            if tag == "next_round" {
                Box::pin(watch_session(&mut game, &dir, 5, None)).await.unwrap();
            }
            game.players = vec![beside("First", 0.0), beside("Second", 500.0), beside("Third", 1_000.0)];
            // It leaves in a direction of its own each time, and the longest way back into shade takes 130 s.
            let (_, log) = Box::pin(watch_session(&mut game, &dir, 150, None)).await.unwrap();
            let _ = std::fs::remove_dir_all(&dir);
            let modes = named(&log, "mode");
            let modes: Vec<_> = modes.iter().map(|mode| mode["to"].as_str().unwrap()).collect();
            assert_eq!((modes, game.shaded()), ends, "{tag}: {:?} {:?}", game.position, game.flown_from);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn an_escape_of_a_ship_that_cannot_move_ends_when_the_fight_is_over() {
        let mut game = LeapGame::new([501_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        (game.rock, game.sunny_k) = (Some(([500_000.0, 0.0, 1_500.0], 1_000.0)), 300.0);
        (game.cruise_mps, game.leap_mps, game.hits) = (0.0, 0.0, vec![(5.0, 16.0)]);
        let (_, log) = watch_game(&mut game, "held", 90, None).await;
        let modes = named(&log, "mode");
        let modes: Vec<_> = modes.iter().map(|mode| mode["to"].as_str().unwrap()).collect();
        assert_eq!(modes, ["Rest", "Escape", "Rest"], "{:?} {:?}", game.position, game.flown_from);
    }

    #[tokio::test(start_paused = true)]
    async fn the_atlas_forgets_a_shade_that_is_gone() {
        let mut game = LeapGame::with_small_rock();
        (game.rock, game.others) = (Some(([9e8, 0.0, 0.0], 60.0)), Vec::new());
        let dir = temp_dir("shade_gone");
        let path = dir.join("atlas.json");
        let mut atlas = Atlas::default();
        for z in [2_000.0, 1e8] {
            let shade = json!({"point": [500_000.0, 0.0, z], "external_k": 2.7, "verified_ms": 1});
            atlas.system_mut(game.system_id()).record_verified_shade(serde_json::from_value(shade).unwrap());
        }
        atlas.save(&path).unwrap();
        Box::pin(watch_session(&mut game, &dir, 60, None)).await.unwrap();
        let left = &Atlas::load(&path).unwrap().systems[&game.system_id()].shades;
        assert_eq!(left.iter().map(|shade| shade.point[2]).collect::<Vec<_>>(), [1e8]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test(start_paused = true)]
    async fn the_atlas_keeps_no_shade_that_the_ship_only_flew_through() {
        for (speed_mps, kept) in [(0.0, 1), (400.0, 0)] {
            let mut game = LeapGame::new([510_000.0, 0.0, -400.0], [0.0; 3], 0.0);
            (game.rock, game.velocity) = (Some(([500_000.0, 0.0, 0.0], 1_000.0)), [0.0, 0.0, speed_mps]);
            (game.sunny_k, game.sun_k) = (200.0, 250.0);
            let dir = temp_dir("flown_through");
            Box::pin(watch_session(&mut game, &dir, 20, None)).await.unwrap();
            let atlas = Atlas::load(&dir.join("atlas.json")).unwrap_or_default();
            let shades = atlas.systems.values().map(|system| system.shades.len()).sum::<usize>();
            assert_eq!(shades, kept, "{speed_mps} m/s: {:?}", game.position);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn daemon_escape_after_a_landing_starts_the_moment_the_game_gives_the_ship_back() {
        for hold_s in [6.13, 17.41] {
            let (mut game, _) = game_with_far_shade();
            (game.landed_s, game.hold_s) = (0.0, hold_s);
            watch_game(&mut game, "escape_after_landing", 26, None).await;
            assert_eq!(game.too_early, 1, "the escape did not begin while the game had the ship");
            let (flown_s, engaged_s) = (game.flown_from[0].0, game.engaged[0].0);
            assert!(flown_s - hold_s < 0.7, "free at {hold_s} s, off at {flown_s:.2} s");
            // The nose is 102 degrees off the line to the shade, and comes to rest on it after 3 s.
            assert!(engaged_s - flown_s < 3.7, "off at {flown_s:.2} s, Leap at {engaged_s:.2} s");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn an_escape_cast_that_arrives_ends_the_contact_it_answered() {
        // Hit by raiders the game does not list, a second time while the cast charges. The last hit
        // finds the ship long after its landing.
        let before = [(10.0, 16.1), (20.0, 49.2)];
        for (tag, after, casts) in [("escape_cast", None, 1), ("escape_again", Some((120.0, 30.0)), 2)] {
            let mut game = LeapGame::new([4.0e9, 0.0, 0.0], [0.0; 3], 0.0);
            game.fit_cast_gear();
            // The client lost the server during an earlier cast.
            game.phase = Some("formation");
            game.hits = before.into_iter().chain(after).collect();
            let (_, log) = watch_game(&mut game, tag, 240, None).await;
            assert!(game.time_s > 200.0, "{tag}: watched for only {:.0} s", game.time_s);
            let landed_s = game.landed_s - after.map_or(0.0, |hit| hit.0);
            assert!((10.0..60.0).contains(&landed_s), "{tag}: landed {landed_s:.1} s after the hit");
            assert_eq!(game.casts.len(), casts, "{tag}: {:?}", named(&log, "arbiter"));
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_with_nothing_to_get_away_with_goes_on_among_strangers() {
        let place = |z: f64| [4.0e9, 0.0, z];
        let route = json!([{"do": "travel", "point": place(2_000.0), "gap": 100.0}]).to_string();
        for (tag, attackers, done) in [("strangers", vec![], 1), ("robber", vec!["Robber"], 0)] {
            let mut game = LeapGame::new(place(0.0), place(2_000.0), 0.0);
            game.strip();
            game.players = vec![("Robber", place(1_000.0), [0.0; 3])];
            game.attackers = attackers;
            let (_, log) = watch_game(&mut game, tag, 60, Some(&route)).await;
            assert_eq!(named(&log, "mission_done").len(), done, "{tag}: {log:#?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_fight_ends_without_a_cast_when_nobody_hits_the_resting_ship_any_more() {
        // Without cast gear, in the light of a weak sun. Two hits 30 s apart belong to one fight.
        for (tag, more, escapes) in [("one_fight", None, 1), ("two_fights", Some((160.0, 16.0)), 2)] {
            let mut game = LeapGame::new([4.0e9, 0.0, 0.0], [0.0; 3], 0.0);
            game.rock = Some(([4.0e9, 0.0, 9.0e9], 1_000.0));
            (game.sun_k, game.sunny_k) = (40.0, 120.0);
            game.hits = [(10.0, 16.0), (40.0, 16.0)].into_iter().chain(more).collect();
            let (_, log) = watch_game(&mut game, tag, 300, None).await;
            let modes: Vec<_> = named(&log, "mode").iter().map(|m| m["to"].clone()).collect();
            let expected = ["Rest"].into_iter().chain([["Escape", "Rest"]; 2].concat());
            let expected: Vec<_> = expected.take(1 + 2 * escapes).collect();
            assert_eq!(modes, expected, "{tag}");
            // It stays where its Leap has taken it, out of reach of whoever hit it.
            assert_eq!(game.engaged.len(), escapes, "{tag}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_that_lands_beside_a_group_is_off_the_moment_the_game_gives_it_back() {
        let hold_s = 17.41;
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        (game.landed_s, game.hold_s) = (0.0, hold_s);
        // Right before its nose.
        let place = |km: f64| [500_000.0 - km * 1_000.0, 0.0, 0.0];
        game.players = [("First", 3.0), ("Second", 4.0), ("Third", 5.0)]
            .map(|(name, km)| (name, place(km), [0.0; 3]))
            .into();
        let (_, log) = watch_game(&mut game, "landing_beside_a_group", 26, None).await;
        let verdict = &named(&log, "group_fire")[0];
        assert_eq!(verdict["verdict"], "leave");
        assert!(verdict["held_s"].as_f64().unwrap() > 6.0, "{verdict}");
        let (flown_s, engaged_s) = (game.flown_from[0].0, game.engaged[0].0);
        assert!(flown_s - hold_s < 0.7, "free at {hold_s} s, off at {flown_s:.2} s");
        // The way out is drawn from 14 to 34 degrees off the line away from them. The Leap may start 60
        // degrees off it, so the ship turns by up to 106 degrees first, which takes it 2.6 s.
        assert!(engaged_s - flown_s < 3.1, "off at {flown_s:.2} s, Leap at {engaged_s:.2} s");
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_the_sun_would_kill_stays_in_shade_beside_a_group_until_it_has_cooled_down_or_is_hit() {
        for (tag, injuries, hits, in_shade, leaves_s) in [
            ("few_injuries", 2.0, vec![], true, 0.0..1.5),
            ("cools_down", 97.0, vec![], true, 10.0..12.0),
            ("is_hit", 97.0, vec![(5.0, 26.0)], true, 5.0..6.5),
            ("in_the_sun", 97.0, vec![], false, 0.0..1.5),
        ] {
            let (mut game, _) = if in_shade { game_at_rest() } else { (game_in_sunlight(77.7), [0.0; 3]) };
            game.players = [("First", 3_000.0), ("Second", 4_000.0), ("Third", 5_000.0)]
                .map(|(name, y)| (name, add(game.position, [0.0, y, 0.0]), [0.0; 3]))
                .into();
            game.hits = hits;
            game.ship.internal_k = 300.0;
            let shell = |heat| json!({"shell_points": injuries, "shell_points_cap": 100.0, "effects": [{"key": "heat", "grace": heat}]});
            for _ in 0..10 {
                game.mock.push_reply("get_shell_status", shell(0.95));
            }
            game.mock.set_default("get_shell_status", shell(0.0));
            let (_, log) = watch_game(&mut game, tag, 30, None).await;
            assert_eq!(named(&log, "group_fire")[0]["verdict"], "leave");
            let flown_s = game.flown_from[0].0;
            assert!(leaves_s.contains(&flown_s), "{tag}: off at {flown_s:.1} s");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn what_is_known_of_one_ship_does_not_hold_for_another_but_a_hit_on_it_counts() {
        // The last case is that of a pilot who has died and wakes up in a new ship somewhere else.
        for (hit, elsewhere) in [(false, false), (true, false), (false, true)] {
            let mut game = LeapGame::with_two_ships().await;
            game.boards_s = vec![2.5, 12.5];
            if hit {
                game.hits = vec![(16.0, 30.0)];
            }
            if elsewhere {
                game.other_ship.as_mut().unwrap().solar_system_id += 1;
            }
            let tag = format!("two_ships_{hit}_{elsewhere}");
            let (_, log) = watch_game(&mut game, &tag, 20, None).await;
            assert_eq!((game.ship.item_id, game.boards_s.len()), (1, 0));
            let modes = named(&log, "mode");
            assert_eq!(modes.iter().any(|mode| mode["to"] == "Escape"), hit, "{modes:?}");
            for never in ["repair", "gate_jump"] {
                assert_eq!(named(&log, never), Vec::<Value>::new(), "{never}");
            }
            assert_eq!(named(&log, "fuel_headroom").len(), 3, "once for each ship boarded");
            assert!(!game.calls.contains_key("refuel"), "both ships have fuel");
            // The batch of reads that first shows the other ship can still ask for it.
            assert!(game.strange_modules <= 1, "{} reads of a beam that is not there", game.strange_modules);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_group_in_the_creche_does_not_stop_the_way_out_though_the_ship_has_a_leap() {
        for (step, begun) in [(r#"{"do": "creche_exit"}"#, true), (r#"{"do": "shade"}"#, false)] {
            let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
            let beside = |z: f64| [500_000.0, 0.0, z];
            game.players = [("First", 3_000.0), ("Second", 4_000.0), ("Third", 5_000.0)]
                .map(|(name, z)| (name, beside(z), [0.0; 3]))
                .into();
            let tag = format!("indoors_{begun}");
            let (_, log) = watch_game(&mut game, &tag, 2, Some(&format!("[{step}]"))).await;
            let modes: Vec<_> = named(&log, "mode").iter().map(|mode| mode["to"].clone()).collect();
            assert_eq!(modes.contains(&json!("Escape")), !begun, "{step}: {modes:?}");
            assert_eq!(game.calls.contains_key("set_ship_power"), begun, "{step}");
            let verdicts = named(&log, "group_fire");
            assert_eq!(verdicts.last().unwrap()["verdict"], if begun { "stranded" } else { "leave" });
        }
    }

    #[tokio::test(start_paused = true)]
    async fn the_hold_after_a_landing_is_no_reason_to_leave_a_single_stranger() {
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        game.landed_s = 0.0;
        game.players = vec![("Stranger", [500_000.0, 3_000.0, 0.0], [0.0; 3])];
        let (_, log) = watch_game(&mut game, "landing_beside_a_stranger", 12, None).await;
        let verdicts = named(&log, "group_fire");
        assert!(verdicts.iter().all(|verdict| verdict["verdict"] == "stay"), "{verdicts:?}");
        assert!(verdicts[0]["held_s"].as_f64().unwrap() > 6.0, "{verdicts:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn the_wait_for_the_next_tick_ends_with_an_event_or_with_the_leap() {
        let (signals, options) = (EventSignals::new(), RunOptions::default());
        let mut client = MockClient::new();
        client.set_default("get_ship_state", json!({"position": [1.0e6, 0.0, 0.0], "speed": 0.0}));
        client.set_default("get_flight_input", json!({"forward": [-1.0, 0.0, 0.0]}));
        let tick = Duration::from_secs(1);
        let looks = |client: &MockClient| {
            client.history().iter().filter(|call| call.command == "get_flight_input").count()
        };

        let started = Instant::now();
        let leg = LeapLeg::toward(&mut client, json!(1), [0.0; 3], 0.0, &RunOptions::default()).await;
        let leap = LeapUnderWay { goal_id: "flight".into(), leg, due: started + tick / 2 };
        let leap = leap.look(&mut client, &options).await;
        assert_eq!(looks(&client), 0, "it looked before the look was due");

        signals.ingest(&json!({"event": "came_to_rest", "payload": {}}), None);
        let leap = wait_for_tick(started + tick, leap, &signals, &mut client, &options).await;
        assert!(leap.is_some() && started.elapsed().is_zero(), "the event did not end the wait");

        // The game refuses the Leap at the first look.
        client.push_error("activate_module", GameError::new(-32000, "client", "no capacitor"));
        let leap = wait_for_tick(started + tick, leap, &signals, &mut client, &options).await;
        assert!(leap.is_none());
        assert_eq!((looks(&client), started.elapsed()), (1, tick / 2), "the next tick is late");

        let leap = wait_for_tick(started + tick, None, &signals, &mut client, &options).await;
        assert!(leap.is_none());
        assert_eq!(started.elapsed(), tick);
    }

    fn named(log: &[Value], name: &str) -> Vec<Value> {
        log.iter().filter(|r| r["name"] == name).map(|r| r["payload"].clone()).collect()
    }

    /// A ship at rest in the shade of a rock, and a point 1.5 km further into that shade.
    fn game_at_rest() -> (LeapGame, Vec3) {
        let mut game = LeapGame::new([501_505.0, 0.0, 0.0], [600_000.0, 0.0, 0.0], 0.0);
        game.rock = Some(([500_000.0, 0.0, 0.0], 325.0));
        (game, [503_005.0, 0.0, 0.0])
    }

    /// A ship at rest in sunlight that does not heat it too much.
    fn game_in_sunlight(cruise_mps: f64) -> LeapGame {
        let (mut game, _) = game_at_rest();
        game.rock = Some(([500_000.0, 0.0, 60_000.0], 325.0));
        (game.sunny_k, game.cruise_mps) = (300.0, cruise_mps);
        game
    }

    /// Fills the hold with fuel and leaves so little in the bays that the daemon refuels at once.
    fn run_low_on_fuel(game: &mut LeapGame) {
        game.fuel_kg = 100.0;
        let fuel = json!({"items": [{"item_id": 5001, "type_name": "D-Fuel", "type_id": 98667, "quantity": 100.0}]});
        game.mock.set_default("list_cargo", fuel);
        game.mock.set_default("refuel", json!({"loads": 1, "pending": false}));
    }

    /// Runs the daemon with `steps` put on its stack after 10 s.
    async fn watch_mission_at_10_s(game: &mut LeapGame, tag: &str, steps: Value) -> Vec<Value> {
        let dir = temp_dir(tag);
        let stack = dir.clone();
        game.then = Some((10.0, Box::new(move || put_on_stack(&stack, &steps.to_string()))));
        let (_, log) = Box::pin(watch_session(game, &dir, 90, None)).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        log
    }

    #[tokio::test(start_paused = true)]
    async fn the_writer_lease_is_held_just_while_the_ship_is_under_way() {
        let (_, there) = game_at_rest();
        let raw = json!([{"do": "call", "command": "fly_to", "arguments": {
            "x": there[0], "y": there[1], "z": there[2], "distance": 100
        }}]);
        // The game would end the flight that a mission leaves behind together with the lease.
        for (tag, steps) in [("leased", json!([{"do": "travel", "point": there, "gap": 100}])), ("leased_raw", raw)] {
            let (mut game, _) = game_at_rest();
            let log = watch_mission_at_10_s(&mut game, tag, steps).await;
            assert_eq!(named(&log, "mission_done").len(), 1, "{:?}", named(&log, "goal_error"));
            let [(from_s, true), (until_s, false)] = game.leases[..] else { panic!("{tag}: {:?}", game.leases) };
            assert!((10.0..12.0).contains(&from_s), "{tag}: held from {from_s} s on");
            assert!((30.0..45.0).contains(&until_s), "{tag}: held until {until_s} s");
            let left_m = norm(sub(there, game.position));
            assert!(left_m < 160.0, "{tag}: ended {left_m:.0} m short");
        }
        // These waits take no end, because they go by the time of day.
        let wait = json!({"do": "wait", "seconds": 60});
        let (mut game, _) = game_at_rest();
        watch_mission_at_10_s(&mut game, "leased_wait", json!([{"do": "travel", "point": there, "gap": 100}, wait])).await;
        assert!(matches!(game.leases[..], [(_, true)]), "a mission on its way: {:?}", game.leases);
        let (mut game, _) = game_at_rest();
        run_low_on_fuel(&mut game);
        watch_game(&mut game, "unleased_wait", 9, Some(&json!([wait]).to_string())).await;
        let only_refuels = matches!(game.leases[..], [(_, true), (_, false)]);
        assert!(only_refuels, "a mission that only waits keeps no one from acting: {:?}", game.leases);
    }

    #[tokio::test(start_paused = true)]
    async fn a_mission_begins_when_another_program_gives_the_lease_back() {
        let (mut game, there) = game_at_rest();
        game.other_writer_s = (5.0, 20.0);
        let log = watch_mission_at_10_s(&mut game, "lease_taken", json!([{"do": "travel", "point": there, "gap": 100}])).await;
        let [(from_s, true), (_, false)] = game.leases[..] else { panic!("{:?}", game.leases) };
        assert!((20.0..21.5).contains(&from_s), "held from {from_s} s on");
        let told = named(&log, "lease");
        assert!(told[0]["error"].as_str().unwrap().contains("held by \"other\""), "{told:?}");
        assert_eq!(told[1..], [json!({"claimed": true, "error": ""})]);
        assert_eq!((named(&log, "goal_error").len(), named(&log, "mission_done").len()), (0, 1));
        assert_eq!(game.flown_from.len(), 1, "one flight, ordered when the ship was free: {:?}", game.flown_from);
    }

    #[tokio::test(start_paused = true)]
    async fn an_escape_flies_off_as_soon_as_another_program_gives_the_lease_back() {
        let mut game = game_in_sunlight(77.7);
        game.other_writer_s = (5.0, 16.0);
        game.raiders = vec![("Frail Mycena", [501_505.0, 9_000.0, 0.0], [0.0; 3])];
        game.hits = vec![(12.0, 26.0)];
        watch_game(&mut game, "escape_lease", 25, None).await;
        let off_s = game.flown_from.first().map(|flight| flight.0);
        assert!(off_s.is_some_and(|at| (16.0..17.5).contains(&at)), "{:?}, leases {:?}", game.flown_from, game.leases);
    }

    #[tokio::test(start_paused = true)]
    async fn an_act_in_between_neither_ends_nor_waits_for_the_flight_of_another() {
        let (mut game, there) = game_at_rest();
        game.mock.set_holds_lease(false);
        // Someone flies by hand.
        game.call("fly_to", json!({"x": there[0], "y": 0.0, "z": 0.0, "distance": 100})).await.unwrap();
        run_low_on_fuel(&mut game);
        watch_game(&mut game, "flown_by_hand", 9, None).await;
        let [(from_s, true), (until_s, false)] = game.leases[..] else { panic!("{:?}", game.leases) };
        let left_m = norm(sub(there, game.position));
        assert!(until_s < 10.0 && left_m > 500.0, "held from {from_s} s until {until_s} s, {left_m:.0} m left");
        game.advance(30.0);
        assert!(norm(sub(there, game.position)) < 160.0, "stopped at {:?}", game.position);
    }

    #[tokio::test(start_paused = true)]
    async fn a_daemon_told_to_stop_stops_its_own_flight_and_no_other() {
        type Ask = fn(&Path, &str) -> Result<()>;
        let asks: [Ask; 2] = [crate::daemon::write_stop_request, crate::daemon::write_swap_request];
        for (ask, own) in asks.into_iter().flat_map(|ask| [(ask, false), (ask, true)]) {
            let dir = temp_dir("told_to_stop");
            let (mut game, there) = game_at_rest();
            if own {
                put_on_stack(&dir, &json!([{"do": "travel", "point": there, "gap": 100}]).to_string());
            } else {
                game.mock.set_holds_lease(false);
                game.call("fly_to", json!({"x": there[0], "y": 0.0, "z": 0.0, "distance": 100})).await.unwrap();
            }
            let control = dir.join("daemon.control.json");
            game.then = Some((5.0, Box::new(move || ask(&control, "test").unwrap())));
            Box::pin(watch_session(&mut game, &dir, 60, None)).await.unwrap();
            assert!((5.0..7.0).contains(&game.time_s), "ended at {} s", game.time_s);
            assert_eq!(game.stops, usize::from(own));
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_that_cannot_move_gives_the_lease_back_in_danger() {
        let mut game = game_in_sunlight(0.0);
        run_low_on_fuel(&mut game);
        game.raiders = vec![("Frail Mycena", [501_505.0, 9_000.0, 0.0], [0.0; 3])];
        game.hits = vec![(5.0, 26.0)];
        let (_, log) = watch_game(&mut game, "sealed_refuel", 30, None).await;
        assert_eq!(named(&log, "mode").last().unwrap()["to"], "Escape");
        let [(_, true), (until_s, false)] = game.leases[..] else { panic!("{:?}", game.leases) };
        assert!(until_s < 12.0, "held until {until_s} s");
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_that_cannot_move_stays_behind_its_shield_and_leaves_the_lease_free() {
        // Shot at in sunlight, where a ship that can move flies off.
        for (cruise_mps, flies) in [(77.7, true), (0.0, false)] {
            let mut game = game_in_sunlight(cruise_mps);
            game.raiders = vec![("Frail Mycena", [501_505.0, 9_000.0, 0.0], [0.0, 1_000.0, 0.0])];
            game.hits = vec![(12.0, 26.0), (15.0, 26.0)];
            let (_, log) = watch_game(&mut game, "sealed", 90, None).await;
            let told: Vec<Value> = named(&log, "held_still").iter().map(|what| what["reason"].clone()).collect();
            let ordered = game.flown_from.len() + game.refused_flights;
            assert_eq!((ordered > 0, !game.leases.is_empty()), (flies, flies), "{told:?}");
            let stays = json!(["the ship cannot move and stays where it is", ""]);
            assert_eq!(json!(told), if flies { json!([]) } else { stays });
            let modes: Vec<Value> = named(&log, "mode").iter().map(|mode| mode["to"].clone()).collect();
            assert!(flies || modes == ["Rest", "Escape", "Rest"], "{modes:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_mission_that_failed_aboard_a_ship_that_cannot_move_holds_up_no_other() {
        let dir = temp_dir("sealed_twice");
        put_on_stack(&dir, r#"[{"do": "call", "command": "jump", "arguments": {}}]"#);
        let mut game = game_in_sunlight(0.0);
        game.gate = Some(([0.0; 3], 18_000.0));
        let (stack, next) = (dir.join("stack.toml"), dir.join("next.json"));
        std::fs::write(&next, r#"[{"do": "call", "command": "stop"}]"#).unwrap();
        let path = next.display().to_string();
        let entry = crate::stack::StackFileEntry { id: "next".into(), priority: 1, path, params: BTreeMap::new() };
        let second = crate::stack::StackFile { format: 1, missions: vec![entry] };
        game.then = Some((20.0, Box::new(move || crate::stack::save_stack_file(&stack, &second).unwrap())));
        let (_, log) = Box::pin(watch_session(&mut game, &dir, 40, None)).await.unwrap();
        assert_eq!((named(&log, "goal_failed").len(), named(&log, "mission_done").len()), (1, 1));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test(start_paused = true)]
    async fn a_travel_to_a_point_in_shade_goes_there_from_other_shade() {
        let point = [500_000.0, 1_500.0, 0.0];
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        let mission = r#"[{"do": "travel", "point": [500000.0, 1500.0, 0.0], "shade": true}]"#;
        let (_, log) = watch_game(&mut game, "to_shade", 60, Some(mission)).await;
        assert_eq!(named(&log, "mission_done").len(), 1, "{:?}", named(&log, "goal_error"));
        let left_m = norm(sub(point, game.position));
        assert!(left_m < 110.0, "{left_m:.0} m left");
    }

    #[tokio::test(start_paused = true)]
    async fn a_travel_to_the_shade_of_an_object_goes_there_from_other_shade() {
        let mut game = LeapGame::new([508_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        game.rock = Some(([500_000.0, 0.0, 0.0], 1_000.0));
        let mission = r#"[{"do": "travel", "target": {"category": "Asteroid"}, "shade": true}]"#;
        let (_, log) = watch_game(&mut game, "to_its_shade", 60, Some(mission)).await;
        assert_eq!(named(&log, "mission_done").len(), 1, "{:?}", named(&log, "goal_error"));
        let left_m = norm(sub([501_300.0, 0.0, 0.0], game.position));
        assert!(left_m < 110.0, "{left_m:.0} m left");
    }

    #[tokio::test(start_paused = true)]
    async fn a_goal_goes_on_elsewhere_after_a_group_came_by() {
        let delegated = r#"[{"do": "wait", "seconds": 90, "parked_ok": 12}]"#;
        let own = r#"[{"do": "wait", "seconds": 90}, {"do": "shade"}]"#;
        let back_to_them = r#"[{"do": "travel", "point": [500000.0, 11000.0, 0.0]}]"#;
        let hit = vec![(9.0, 26.0)];
        for (mission, hits, ends) in [
            (delegated, vec![], [1, 0, 0, 0]),
            (delegated, hit.clone(), [0, 1, 0, 1]),
            (own, vec![], [1, 0, 0, 0]),
            (own, hit, [0, 1, 0, 1]),
            // Without damage, while it turns to leave them.
            (own, vec![(7.5, 0.0)], [0, 1, 0, 0]),
            (back_to_them, vec![], [0, 1, 0, 0]),
        ] {
            let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
            let coming = ([500_000.0, 3_000.0, 20_000.0], [0.0, 0.0, -500.0]);
            game.players = ["First", "Second", "Third"].map(|name| (name, coming.0, coming.1)).into();
            game.fit_cast_gear();
            game.hits = hits.clone();
            let (state, log) = watch_game(&mut game, "a_group", 150, Some(mission)).await;
            let ended = |name| named(&log, name).len();
            let failed = named(&log, "goal_failed");
            let seen = [ended("mission_done"), failed.len(), state.goals.len(), game.plots.len()];
            assert_eq!(seen, ends, "[done, failed, under way, casts] of {mission}, hits {hits:?}: {failed:?}");
            assert!(!game.engaged.is_empty(), "{mission} stayed beside them");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn no_goal_goes_into_shade_beside_players() {
        let rock = [520_000.0, 0.0, 0.0];
        let beside_it = |name, y: f64| (name, [521_000.0, y, 0.0], [0.0; 3]);
        for players in [vec![], vec![beside_it("First", 1_500.0), beside_it("Second", -1_500.0)]] {
            let mut game = LeapGame::new([500_000.0, 0.0, 0.0], rock, 0.0);
            (game.rock, game.sunny_k) = (Some((rock, 1_000.0)), 200.0);
            let is_free = players.is_empty();
            game.players = players;
            let (state, log) = watch_game(&mut game, "shade", 60, Some(r#"[{"do": "shade"}]"#)).await;
            let ends = (named(&log, "mission_done").len(), state.goals.len(), game.flown_from.is_empty());
            assert_eq!(ends, if is_free { (1, 0, false) } else { (0, 1, true) });
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_ship_drifting_by_does_not_end_a_step_the_leap_could_leave() {
        let here = [500_000.0, 0.0, 0.0];
        let step = r#"{"do": "wait", "seconds": 1, "parked_ok": 12}"#;
        let mission = format!("[{}]", [step; 8].join(", "));
        for (tag, leap_online, done) in [("drifter", true, 1), ("drifter_no_leap", false, 0)] {
            let mut game = LeapGame::new(here, [0.0; 3], 0.0);
            game.players = vec![("Drifter", [500_000.0, 22_900.0, 0.0], [0.0, -14.2, 0.0])];
            if !leap_online {
                let offline = json!({"ship_powered": true, "modules": [
                    {"module_id": 102, "name": "Leap", "online": false, "abilities": [
                        {"ability": "activate_effect", "usable": false, "reason": "offline"}
                    ]}
                ]});
                game.mock.set_default("list_abilities", offline);
            }
            let (_, log) = watch_game(&mut game, tag, 30, Some(&mission)).await;
            assert_eq!(named(&log, "mission_done").len(), done, "{tag}: {:?}", named(&log, "contact"));
            assert_eq!(game.position == here, leap_online, "{tag}: the ship left or stayed");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn the_daemon_leaps_out_of_a_group_it_could_not_leave_in_time_and_logs_the_verdicts() {
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        game.players = vec![
            ("First", [500_000.0, 3_000.0, 0.0], [0.0; 3]),
            ("Second", [500_000.0, 4_000.0, 0.0], [0.0; 3]),
            ("Third", [500_000.0, 5_000.0, 0.0], [0.0; 3]),
        ];
        let (_, log) = watch_game(&mut game, "group", 60, None).await;
        assert_eq!(game.engaged.len(), 1);
        let left = norm(sub(game.position, game.players[0].1));
        assert!(left > 25_000.0, "stopped {left:.0} m from them");
        let verdicts = named(&log, "group_fire");
        let told: Vec<_> = verdicts
            .iter()
            .map(|v| (v["verdict"].as_str().unwrap(), v["attackers"].as_array().unwrap().len()))
            .collect();
        assert_eq!((told[0], told[told.len() - 1]), (("leave", 3), ("stay", 0)), "{told:?}");
        assert!(verdicts[0]["death_chance"].as_f64().unwrap() > 0.5);
        assert!(verdicts[0]["damage_at_escape"].as_f64().unwrap() > 2_100.0);
        assert!(verdicts[0]["seconds_to_safety"].as_f64().unwrap() > 9.0);
    }

    #[tokio::test(start_paused = true)]
    async fn the_daemon_leaves_a_neighbour_once_the_weapons_file_shows_linked_lasers() {
        const KNOWN: &str = r#"{"pilots": {"Neighbour": {"Cutting Laser": 4}}}"#;
        for (tag, written, leaves) in [("weapons", KNOWN, true), ("half_a_file", &KNOWN[..20], false)] {
            let beside = temp_dir("weapons_file");
            std::fs::write(beside.join("overlay.toml"), "avoid_pilots = []\n").unwrap();
            let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
            game.players = vec![("Neighbour", [500_000.0, 3_000.0, 0.0], [0.0; 3])];
            let weapons = beside.join(crate::overlay::WEAPONS_FILE);
            game.then = Some((10.0, Box::new(move || std::fs::write(weapons, written).unwrap())));
            let overlay_path = Some(beside.join("overlay.toml"));
            let (_, log) = watch_game_with(&mut game, tag, 40, None, overlay_path).await;
            let _ = std::fs::remove_dir_all(&beside);

            let verdicts = named(&log, "group_fire");
            let told = |i: usize| (&verdicts[i]["verdict"], &verdicts[i]["attackers"][0]["together"]);
            assert_eq!(told(0), (&json!("stay"), &Value::Null), "{tag}");
            if leaves {
                assert_eq!(told(1), (&json!("leave"), &json!(4.0)));
                assert_eq!(named(&log, "overlay_reloaded")[0]["known_weapons"], 1);
                let left_s = game.engaged[0].0;
                assert!((10.0..20.0).contains(&left_s), "left after {left_s:.1} s");
            } else {
                assert_eq!((verdicts.len(), game.engaged.len()), (1, 0));
                assert_eq!(named(&log, "overlay_refused").len(), 1);
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_mission_keeps_out_of_an_avoid_zone_the_overlay_names_while_the_daemon_runs() {
        const DEN: &str = "[[avoid_zones]]\nname = \"Den\"\nposition = [900000.0, 0.0, 0.0]\nradius_m = 5000.0\n";
        let here = [500_000.0, 0.0, 0.0];
        for step in ["travel", "route", "cast"] {
            for (written, goes) in [(DEN, false), ("avoid_pilots = []\n\n", true)] {
                let beside = temp_dir("den");
                let overlay = beside.join("overlay.toml");
                std::fs::write(&overlay, "avoid_pilots = []\n").unwrap();
                let mut game = LeapGame::new(here, [0.0; 3], 0.0);
                let path = overlay.clone();
                game.then = Some((2.0, Box::new(move || std::fs::write(path, written).unwrap())));
                let mission = format!(
                    r#"[{{"do": "wait", "seconds": 1, "parked_ok": 12}}, {{"do": "wait", "seconds": 1, "parked_ok": 12}},
                        {{"do": "wait", "seconds": 1, "parked_ok": 12}}, {{"do": "wait", "seconds": 1, "parked_ok": 12}},
                        {{"do": "{step}", "point": [900000.0, 0.0, 0.0]}}]"#
                );
                let (_, log) = watch_game_with(&mut game, step, 130, Some(&mission), Some(overlay)).await;
                let _ = std::fs::remove_dir_all(&beside);
                assert_eq!(named(&log, "overlay_reloaded").len(), 1, "{step}");
                if goes {
                    assert_eq!(named(&log, "mission_done").len(), 1, "{step}: {:?}", named(&log, "goal_error"));
                } else {
                    let why = named(&log, "goal_failed")[0]["error"].to_string();
                    assert!(why.contains("avoid zone"), "{step}: {why}");
                    assert_eq!(game.position, here, "{step}");
                }
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn the_daemon_counts_a_catch_by_our_own_locus_as_arrival_and_ends_a_mission_at_a_strange_one() {
        let (here, home) = ([172.0e9, 0.0, 0.0], [82.0e9, 0.0, 0.0]);
        let mission = r#"[{"do": "cast", "point": [82e9, 0.0, 0.0], "refuel": false}]"#;
        for (tag, ours, ended) in [("our_locus", true, "mission_done"), ("trap", false, "goal_failed")] {
            let mut game = LeapGame::new(here, home, 0.0);
            game.locus = Some((home, ours));
            let (_, log) = watch_game(&mut game, tag, 20, Some(mission)).await;
            let ends = |name: &str| named(&log, name).len();
            assert_eq!((ends("mission_done"), ends("goal_failed")), (usize::from(ours), usize::from(!ours)));
            assert_eq!((ends("goal_error"), ends(ended)), (usize::from(!ours), 1), "{tag}");
            assert_eq!((game.casts.len(), game.flown_from.len()), (1, 0), "{tag}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn the_daemon_casts_to_another_star_and_ends_the_mission_when_a_hull_stays_behind() {
        for (tag, distance_m, fails, lays, end) in [
            ("star", 15.0, None, 1, "mission_done"),
            ("left_behind", 44.0, None, 1, "goal_failed"),
            ("nowhere", 15.0, Some("nowhere"), 2, "goal_failed"),
        ] {
            let mut game = LeapGame::new([2.0e12, 0.0, 0.0], [0.0; 3], 0.0);
            (game.laid.torches, game.laid.hulls, game.laid.fails) = (6, vec![("Barge", distance_m)], fails);
            let dir = temp_dir(tag);
            put_on_stack(&dir, r#"[{"do": "laid_cast", "system": "SYS-B", "along": ["Barge"]}]"#);
            let (_, log) = Box::pin(watch_session(&mut game, &dir, 20, None)).await.unwrap();
            let atlas = ghost_world::atlas::Atlas::load(&dir.join("atlas.json")).unwrap();
            let _ = std::fs::remove_dir_all(&dir);
            let count = |name: &str| named(&log, name).len();
            assert_eq!((count("mission_done") + count("goal_failed"), count(end)), (1, 1), "{tag}");
            let there = if fails.is_none() { 4 } else { 0 };
            assert_eq!((game.laid.laid.len(), game.jump_stage()), (lays, there), "{tag}");
            assert_eq!(atlas.shortest_gate_route(30_000_001, 30_000_002), None, "a cast is no gate");
            assert_eq!(count("gate_jump"), 0);
            let landed = named(&log, "cast_completed");
            assert!(landed.iter().all(|cast| cast["dest_system_id"] == 30_000_002), "{landed:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn the_daemon_comes_home_from_beyond_a_systems_edge_though_a_cast_misses() {
        for (tag, misses) in [("home", 0), ("home_at_last", 1)] {
            let mut game = LeapGame::new([2.0e12, 0.0, 0.0], [0.0; 3], 0.0);
            (game.laid.torches, game.laid.scatter_m, game.laid.misses) = (9, 9.9e9, misses);
            let dir = temp_dir(tag);
            put_on_stack(&dir, r#"[
                {"do": "laid_cast", "point": [1.0e14, 0, 0]},
                {"do": "laid_cast", "system": "30000002", "size_ls": 50000}
            ]"#);
            let (_, log) = Box::pin(watch_session(&mut game, &dir, 40, None)).await.unwrap();
            let atlas = ghost_world::atlas::Atlas::load(&dir.join("atlas.json")).unwrap();
            let _ = std::fs::remove_dir_all(&dir);
            let errors = named(&log, "goal_error");
            assert_eq!((named(&log, "mission_done").len(), errors.len()), (1, misses), "{tag}: {errors:?}");
            assert_eq!((game.system_id(), game.laid.laid.len()), (30_000_002, 2 + misses), "{tag}");
            assert_eq!(atlas.shortest_gate_route(30_000_001, 30_000_002), None, "a cast is no gate");
            let between = game.laid.laid.windows(2).map(|lays| lays[1].0 - lays[0].0);
            let slowest_s = between.fold(0.0, f64::max);
            assert!(slowest_s < 42.0, "{tag}: {slowest_s:.1} s from one lay to the next");
        }
    }

    /// Watches the game for `ticks` with fight-back on, and a duel policy that says to fight Raider and holds for
    /// `holds_s` more.
    async fn watch_fight(game: &mut LeapGame, tag: &str, holds_s: i64, ticks: u64) -> Vec<Value> {
        let beside = temp_dir(&format!("{tag}_policy"));
        let until_s = (now_ms() / 1_000).saturating_add_signed(holds_s);
        let policy = json!({
            "schema": "ghost.duel_policy.v1",
            "valid_until_utc": format!("unix:{until_s}"),
            "pilots": {"Raider": {"verdict": "fight", "gate_pass": true, "win_p10": 1.0}}
        });
        let path = beside.join("policy.json");
        std::fs::write(&path, policy.to_string()).unwrap();
        let overlay = beside.join("overlay.toml");
        std::fs::write(&overlay, format!("fight_back = true\nduel_policy_path = {path:?}\n")).unwrap();
        let (_, log) = watch_game_with(game, tag, ticks, None, Some(overlay)).await;
        let _ = std::fs::remove_dir_all(&beside);
        log
    }

    /// A ship with a Railgun that fires with `command`, and Raider 22 km away with this velocity, attacking it.
    fn attacked(command: &str, velocity: Vec3) -> LeapGame {
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        game.fit_railgun(command);
        game.players = vec![("Raider", [500_000.0, 0.0, 22_000.0], velocity)];
        game.attackers = vec!["Raider"];
        game
    }

    /// The hits of the game's Railgun on `ship`, those told and those still on their way.
    fn hits_on(game: &LeapGame, ship: &str) -> usize {
        let gun = game.gun.as_ref().unwrap();
        let told = gun.told.iter().filter(|(_, text)| text.contains(&format!("to {ship} - Railgun - Hits")));
        told.count() + gun.hits.iter().filter(|hit| hit.1 == ship).count()
    }

    #[tokio::test(start_paused = true)]
    async fn the_daemon_fights_by_a_duel_policy_until_its_end_with_a_gun_it_activates_or_aims() {
        for (tag, holds_s, fires_with, passes, leaves) in [
            ("policy", 3_600, "activate_module", true, false),
            ("old_policy", -1, "activate_module", false, true),
            ("aimed", 3_600, "fire_weapon", true, false),
        ] {
            let mut game = attacked(fires_with, [0.0; 3]);
            let log = watch_fight(&mut game, tag, holds_s, 60).await;
            let gate = &named(&log, "duel_gate")[0];
            assert_eq!((&gate["attacker_name"], &gate["gate_pass"]), (&json!("Raider"), &json!(passes)), "{gate}");
            let left_m = norm(sub(game.position, game.players[0].1));
            assert_eq!(left_m > 25_000.0, leaves, "{tag}: {left_m:.0} m from the attacker");
            if let Some(gun) = &game.gun {
                assert!(!gun.shots.is_empty() && hits_on(&game, "Raider") == gun.shots.len(), "{tag}: {:?}", gun.told);
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn fight_back_leads_its_shots_at_a_moving_attacker_and_loads_the_gun() {
        let mut game = attacked("fire_weapon", [70.0, -40.0, 20.0]);
        game.gun.as_mut().unwrap().loaded = 2;
        let log = watch_fight(&mut game, "moving_attacker", 3_600, 40).await;
        let gun = game.gun.as_ref().unwrap();
        assert!(gun.shots.len() >= 4 && gun.loads >= 1, "{} shots, {} loads", gun.shots.len(), gun.loads);
        assert_eq!((hits_on(&game, "Raider"), named(&log, "fight_shot").len()), (gun.shots.len(), gun.shots.len()));
    }

    #[tokio::test(start_paused = true)]
    async fn fight_back_holds_fire_while_another_player_is_near_the_line() {
        let mut game = attacked("fire_weapon", [0.0; 3]);
        // Behind the attacker, and leaving the line at 60 m/s.
        game.players.push(("Bystander", [500_000.0, 0.0, 30_000.0], [60.0, 0.0, 0.0]));
        watch_fight(&mut game, "bystander", 3_600, 30).await;
        // A player has to be 25 m + 3 s at 80 m/s + 250 m from the line of a long shot.
        let clear_s = (25.0 + 3.0 * 80.0 + 250.0) / 60.0;
        let shots = &game.gun.as_ref().unwrap().shots;
        assert!(!shots.is_empty() && shots.iter().all(|shot| shot.0 >= clear_s), "{shots:?}");
        assert_eq!(hits_on(&game, "Bystander"), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn fight_back_gets_away_when_the_aimed_gun_cannot_fire() {
        for tag in ["out_of_slugs", "short_of_capacitor"] {
            let mut game = attacked("fire_weapon", [0.0; 3]);
            if tag == "out_of_slugs" {
                let gun = game.gun.as_mut().unwrap();
                (gun.loaded, gun.spare) = (0, 0);
            } else {
                game.capacitor_mj = 20.0;
            }
            watch_fight(&mut game, tag, 3_600, 60).await;
            let left_m = norm(sub(game.position, game.players[0].1));
            assert!(game.gun.as_ref().unwrap().shots.is_empty() && left_m > 25_000.0, "{tag}: {left_m:.0} m");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn the_daemon_leaves_a_gun_that_reaches_it_from_beyond_25_km() {
        const KNOWN: &str = r#"{
            "pilots": {"Gunner": {"Long Gun": 2}},
            "weapons": {"Long Gun": {"range_m": 40000, "damage_by_s": [600, 600, 1200]}}
        }"#;
        let beside = temp_dir("long_gun");
        std::fs::write(beside.join("overlay.toml"), "avoid_pilots = []\n").unwrap();
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        game.players = vec![("Gunner", [500_000.0, 0.0, 30_000.0], [0.0; 3])];
        let weapons = beside.join(crate::overlay::WEAPONS_FILE);
        game.then = Some((5.0, Box::new(move || std::fs::write(weapons, KNOWN).unwrap())));
        let overlay_path = Some(beside.join("overlay.toml"));
        let (_, log) = watch_game_with(&mut game, "gunner", 60, None, overlay_path).await;
        let _ = std::fs::remove_dir_all(&beside);
        let left = norm(sub(game.position, game.players[0].1));
        assert!(left > 40_000.0, "stopped {left:.0} m from it: {:?}", named(&log, "contact"));
        assert_eq!(game.engaged.len(), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn a_long_chain_of_loots_does_not_look_dead() {
        let here = [500_000.0, 0.0, 0.0];
        let names = ["a", "b", "c", "d", "e", "f"];
        let mut game = LeapGame::new(here, [0.0; 3], 0.0);
        let beside = |(name, i)| (name, "Spawn Container", add(here, [0.0, 300.0 * i, 0.0]));
        game.wrecks = names.into_iter().zip([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).map(beside).collect();
        game.room_m3 = Some(70.0);
        let round = r#"[{"do": "wreck_round", "refuel": false}]"#;
        let (_, log) = watch_game(&mut game, "chain_of_loots", 40, Some(round)).await;
        assert_eq!((named(&log, "mission_done").len(), &game.looted[..]), (1, &names[..]));
        assert_eq!(game.flown_from.len(), 0, "a chain without a flight in it");
    }

    const ROUNDS: &str = r#"[{"do": "wreck_round", "refuel": false, "repeat": true}]"#;

    #[tokio::test(start_paused = true)]
    async fn a_round_that_repeats_leaves_the_ship_to_others_until_new_wrecks_are_due() {
        let here = [500_000.0, 0.0, 0.0];
        let wreck = |id, km: f64| (id, "Spawn Container", add(here, [0.0, 1_000.0 * km, 0.0]));
        let mut game = LeapGame::new(here, [0.0; 3], 0.0);
        (game.wrecks, game.sealed) = (vec![wreck("first", 0.3), wreck("sealed", 0.6)], vec!["sealed"]);
        game.exchanges = vec![(100.0 * 60.0, vec![wreck("second", 0.3)])];
        let dir = temp_dir("rounds");
        put_on_stack(&dir, ROUNDS);
        let (state_path, copy) = (dir.join("daemon_state.json"), dir.join("after_the_round.json"));
        game.then = Some((15.0, Box::new(move || drop(std::fs::copy(state_path, copy)))));
        Box::pin(watch_session(&mut game, &dir, 20, None)).await.unwrap();
        assert!(matches!(game.leases[..], [(_, true), (_, false)]), "{:?}", game.leases);
        let saved = std::fs::read_to_string(dir.join("after_the_round.json")).unwrap();
        assert!(saved.contains("due_ms"), "a crash would bring the next round forward: {saved}");

        // Another mission flies meanwhile, and a restart does not bring the next round forward.
        let flight = r#"[{"do": "travel", "point": [503000, 0, 0], "gap": 100}]"#;
        put_all_on_stack(&dir, &[("flight", ROUNDS), ("trip", flight)]);
        let (_, log) = Box::pin(watch_session(&mut game, &dir, 60, None)).await.unwrap();
        assert_eq!(named(&log, "mission_done"), [json!({"goal_id": "trip"})], "{:?}", named(&log, "goal_error"));
        assert_eq!((named(&log, "round_done").len(), &game.looted[..]), (1, &["first"][..]));

        // It finds only what it knows after 68 minutes, and what is new 45 minutes later.
        for (until_min, looted) in [(67.5, vec!["first"]), (111.0, vec!["first"]), (112.5, vec!["first", "second"])] {
            game.pass(until_min * 60.0 - game.time_s).await;
            Box::pin(watch_session(&mut game, &dir, 60, None)).await.unwrap();
            assert_eq!(game.looted, looted, "after {until_min} min");
        }
        put_all_on_stack(&dir, &[("trip", flight)]);
        let (state, log) = Box::pin(watch_session(&mut game, &dir, 5, None)).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let rounds = named(&log, "round_done");
        assert_eq!(rounds.len(), 3, "{rounds:?}");
        for (round, (new_wrecks, pace_s)) in rounds.iter().zip([(2, 68.0 * 60.0), (0, 45.0 * 60.0), (1, 68.0 * 60.0)]) {
            // The time goes by the start of a round, and each took some seconds.
            let took_s = pace_s - round["next_in_s"].as_f64().unwrap();
            assert_eq!((&round["found"]["new_wrecks"], (1.0..30.0).contains(&took_s)), (&json!(new_wrecks), true), "{round}");
        }
        assert_eq!((named(&log, "goal_removed").len(), state.goals), (1, vec![]));
    }

    #[tokio::test(start_paused = true)]
    async fn a_round_that_fails_brings_the_ship_home_and_flies_again_when_the_next_is_due() {
        let home = [500_000.0, 0.0, 0.0];
        let garden = [128.0e9, 0.0, 0.0];
        let lookout = json!({"point": garden, "beacons": [add(garden, [0.0, 90_000.0, 0.0])]});
        let round = json!([{
            "do": "wreck_round", "refuel": false, "repeat": true, "return_to": home, "lookouts": [lookout]
        }]);
        let wreck = |id, km: f64| (id, "Spawn Container", add(garden, [0.0, 0.0, 1_000.0 * km]));
        let attack = || vec![(150.0, 300.0)];
        let pursuit = vec![(150.0, 300.0), (152.5, 100.0), (155.0, 100.0), (157.5, 100.0)];
        for (tag, hits, is_home_shut, visited, errors) in [
            ("attacked", attack(), false, &["first", "second"][..], &["displaced by escape"][..]),
            // Again and again, also while it turns for its cast home.
            ("pursued", pursuit, false, &["first", "second"], &["displaced by escape"]),
            ("home_shut", attack(), true, &["first", "second"], &["displaced by escape", "unreachable"]),
            ("no_scanner", vec![], false, &[], &["requires an installed Directional Scanner"]),
        ] {
            let mut game = LeapGame::new(home, garden, 72.0);
            (game.fuel_kg, game.hits) = (5_000.0, hits);
            game.wrecks = vec![wreck("first", 100.0), wreck("second", 200.0), wreck("third", 300.0)];
            game.cover = is_home_shut.then_some((home, 80_000.0));
            if visited.is_empty() {
                game.strip();
            }
            let dir = temp_dir(&format!("rounds_{tag}"));
            put_on_stack(&dir, &round.to_string());
            let start_ms = now_ms();
            let (state, log) = Box::pin(watch_session(&mut game, &dir, 150, None)).await.unwrap();
            let done = named(&log, "round_done");
            let [done] = &done[..] else { panic!("{tag}: {done:?} {:?}", named(&log, "arbiter")) };
            let found = &done["found"];
            assert_eq!((&found["visited"], &found["returned"]), (&json!(visited), &json!(!is_home_shut)), "{tag}: {done}");
            let told: Vec<_> = found["errors"].as_array().unwrap().iter().map(|why| why.as_str().unwrap()).collect();
            let are_told = told.iter().zip(errors).all(|(told, why)| told.contains(why));
            assert!(told.len() == errors.len() && are_told, "{tag}: {told:?}");
            assert_eq!(norm(sub(game.position, home)) < 700.0, !is_home_shut, "{tag}: at {:?}", game.position);
            assert_eq!((state.goals.len(), named(&log, "goal_failed").len()), (1, 0), "{tag}");
            // The next comes at its time, or sooner after one that met no new wrecks.
            let pace_min = if visited.is_empty() { 45.0 } else { 68.0 };
            let due_s = (state.goals[0].next_round().unwrap().due_ms - start_ms) as f64 / 1_000.0;
            assert!((0.0..10.0).contains(&(due_s - pace_min * 60.0)), "{tag}: due after {due_s} s");

            game.cover = None;
            game.fit_cast_gear();
            game.pass((pace_min + 1.0) * 60.0 - game.time_s).await;
            let (_, log) = Box::pin(watch_session(&mut game, &dir, 60, None)).await.unwrap();
            let _ = std::fs::remove_dir_all(&dir);
            assert_eq!((named(&log, "round_done").len(), game.looted.last()), (2, Some(&"third")), "{tag}");
            assert!(norm(sub(game.position, home)) < 700.0, "{tag}: at {:?}", game.position);
        }
    }

    #[test]
    fn a_late_way_home_does_not_put_off_the_next_round() {
        let round = r#"[{"do": "wreck_round", "repeat": true, "return_to": [500000, 0, 0]}]"#;
        let steps = crate::step::parse_mission_str(round).unwrap();
        let goals = vec![mission_to_active_goal("rounds", 1, "sha", &steps).unwrap()];
        let mut state = ArbiterState { goals, ..ArbiterState::default() };
        let options = RunOptions::default();
        let start_ms = 1_800_000_000_000;
        assert!(book_round(&mut state, "rounds", Err("displaced by escape"), start_ms, 7, &options));
        let booked = state.goals[0].next_round().cloned().unwrap();
        assert_eq!((booked.due_ms, state.goals[0].comes_home()), (start_ms + 45 * 60_000, true));
        // The ship hid for half an hour first.
        assert!(book_round(&mut state, "rounds", Ok(&json!({})), start_ms + 30 * 60_000, 7, &options));
        assert_eq!(state.goals[0].next_round(), Some(&NextRound { ended_early: None, ..booked }));
    }

    #[tokio::test(start_paused = true)]
    async fn a_round_that_fails_in_the_sun_ends_in_shade_unless_it_has_a_way_home() {
        let here = [500_000.0, 0.0, 3_000.0];
        for (tag, home) in [("stranded", None), ("homeward", Some([500_000.0, 0.0, 9_000.0]))] {
            let mut game = LeapGame::new(here, [0.0; 3], 0.0);
            // A sun that heats the ship too little for an escape.
            (game.rock, game.sun_k, game.sunny_k) = (Some(([500_000.0, 0.0, 0.0], 1_000.0)), 350.0, 200.0);
            game.strip();
            let round = json!([{
                "do": "wreck_round", "refuel": false, "repeat": true, "return_to": home,
                "lookouts": [{"point": here, "beacons": [add(here, [0.0, 0.0, 90_000.0])]}]
            }]);
            let (state, log) = watch_game(&mut game, tag, 90, Some(&round.to_string())).await;
            let found = &named(&log, "round_done")[0]["found"];
            assert_eq!((state.goals.len(), &found["returned"]), (1, &json!(home.is_some())), "{tag}: {found}");
            assert_eq!(found["errors"].as_array().unwrap().len(), 1, "{tag}: {found}");
            let at = game.position;
            assert!(home.map_or(game.shaded(), |home| norm(sub(at, home)) < 700.0), "{tag}: at {at:?}");
            let sought_shade = named(&log, "arbiter").iter().any(|won| won["goal_id"] == "P1:park");
            assert_eq!(sought_shade, home.is_none(), "{tag}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_round_that_rests_stays_on_the_stack_when_the_ship_has_to_escape() {
        let here = [500_000.0, 0.0, 0.0];
        for (away_m, hits, modes) in [
            (0.0, vec![(60.0, 300.0)], &["Rest", "Mission", "Rest", "Escape", "Rest"][..]),
            // The first hit interrupts the round.
            (5_000.0, vec![(10.0, 300.0), (200.0, 300.0)], &["Rest", "Mission", "Escape", "Rest", "Escape", "Rest"]),
        ] {
            let mut game = LeapGame::new(here, [0.0; 3], 0.0);
            (game.wrecks, game.hits) = (vec![("first", "Spawn Container", add(here, [0.0, away_m, 0.0]))], hits);
            let dir = temp_dir("rounds_escape");
            put_on_stack(&dir, ROUNDS);
            let (state, log) = Box::pin(watch_session(&mut game, &dir, 300, None)).await.unwrap();
            let _ = std::fs::remove_dir_all(&dir);
            let entered: Vec<_> = named(&log, "mode").iter().map(|mode| mode["to"].clone()).collect();
            assert_eq!(entered, modes);
            let rounds = named(&log, "round_done");
            assert_eq!((rounds.len(), named(&log, "goal_failed").len(), state.goals.len()), (1, 0, 1), "{rounds:?}");
            assert_eq!(rounds[0]["found"]["errors"].is_array(), away_m > 0.0, "{rounds:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_round_that_repeats_does_not_take_the_ship_from_a_mission_that_waits() {
        let here = [500_000.0, 0.0, 0.0];
        let mut game = LeapGame::new(here, [0.0; 3], 0.0);
        (game.printer.borrow_mut().job_s, game.wrecks) = (Some(30.0), vec![("first", "Spawn Container", here)]);
        let print = json!({"do": "craft", "module_id": PRINTER_ID, "recipe_id": 300, "runs": 5});
        let mission = json!([print, {"do": "travel", "point": [503000, 0, 0], "gap": 100}]).to_string();
        let dir = temp_dir("rounds_wait");
        put_all_on_stack(&dir, &[("trip", mission.as_str()), ("rounds", ROUNDS)]);
        let (_, log) = Box::pin(watch_session(&mut game, &dir, 120, None)).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let order: Vec<_> = log.iter().filter_map(|r| r["name"].as_str().filter(|n| n.ends_with("_done"))).collect();
        assert_eq!(order, ["mission_done", "round_done"], "{:?}", named(&log, "arbiter"));
    }

    #[tokio::test(start_paused = true)]
    async fn a_round_that_repeats_waits_while_the_ship_is_in_another_system() {
        let gate = [500_000.0, 0.0, 0.0];
        let mut game = LeapGame::new([520_000.0, 0.0, 0.0], gate, 0.0);
        game.gate = Some((gate, 18_200.0));
        game.wrecks = vec![("first", "Spawn Container", [520_000.0, 0.0, 300.0])];
        let dir = temp_dir("rounds_elsewhere");
        put_all_on_stack(&dir, &[("rounds", ROUNDS), ("trip", r#"[{"do": "jump", "gate_to": "SYS-B"}]"#)]);
        Box::pin(watch_session(&mut game, &dir, 60, None)).await.unwrap();
        assert_eq!((&game.looted[..], game.jump_stage()), (&["first"][..], 4));
        game.pass(70.0 * 60.0).await;
        let (state, log) = Box::pin(watch_session(&mut game, &dir, 10, None)).await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!((named(&log, "round_done").len(), state.goals.len()), (1, 1), "{:?}", named(&log, "arbiter"));
    }

    #[test]
    fn a_round_that_is_not_due_has_no_say_in_what_the_ship_may_do() {
        let goal = |id: &str, steps: Value| {
            let steps = crate::step::parse_mission_str(&steps.to_string()).unwrap();
            mission_to_active_goal(id, 1, "sha", &steps).unwrap()
        };
        let round = goal("rounds", json!([{"do": "wreck_round", "repeat": true, "parked_ok": 3}]));
        let mut goals = [round, goal("trip", json!([{"do": "creche_exit"}]))];
        assert_eq!((active_step_parked_ok(&goals, 7), is_indoors(&goals, 7)), (Some(3), false));
        for (due_ms, system, rests) in [(now_ms() + 60_000, 7, true), (now_ms(), 8, true), (now_ms(), 7, false)] {
            let GoalKind::DelegatedStep { next, .. } = &mut goals[0].goal else { panic!("{goals:?}") };
            *next = Some(NextRound { due_ms, solar_system_id: 7, ..NextRound::default() });
            let expected = if rests { (None, true) } else { (Some(3), false) };
            assert_eq!((active_step_parked_ok(&goals, system), is_indoors(&goals, system)), expected, "{due_ms} {system}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_call_that_stays_open_is_named_and_one_without_an_answer_ends_the_session() {
        let gate = [500_000.0, 0.0, 0.0];
        let mission = r#"[{"do": "jump", "gate_to": "SYS-B"}]"#;
        for (tag, mute_s) in [("held_jump", f64::INFINITY), ("no_answer", 20.0)] {
            let mut game = LeapGame::new([520_000.0, 0.0, 0.0], gate, 0.0);
            game.gate = Some((gate, 18_200.0));
            game.gate_loads_s = [30.0].into();
            game.mute_s = mute_s;
            let dir = temp_dir(tag);
            put_on_stack(&dir, mission);
            let ended = Box::pin(watch_session(&mut game, &dir, 60, None)).await;
            let log = decisions(&dir.join("watch.ndjson"));
            let _ = std::fs::remove_dir_all(&dir);
            assert_eq!(named(&log, "slow_answer")[1], json!({"calls": ["jump"], "waited_s": 4}), "{tag}");
            match ended {
                Ok(_) => assert_eq!((tag, named(&log, "mission_done").len()), ("held_jump", 1)),
                Err(err) => {
                    assert_eq!((tag, format!("{err:#}").contains("no answer")), ("no_answer", true), "{err:#}");
                    assert!(game.time_s < 20.0 + 45.0 + 15.0, "ended after {:.0} s", game.time_s);
                }
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_jump_neither_ends_the_session_nor_counts_as_strain_to_escape() {
        let gate = [500_000.0, 0.0, 0.0];
        let mut game = LeapGame::new([520_000.0, 0.0, 0.0], gate, 0.0);
        game.gate = Some((gate, 18_200.0));
        game.call("jump", json!({"ball_id": "gate-1"})).await.unwrap();
        let dir = temp_dir("jump_by_hand");
        let (_, log) = Box::pin(watch_session(&mut game, &dir, 25, None)).await.unwrap();
        let atlas = ghost_world::atlas::Atlas::load(&dir.join("atlas.json")).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(game.jump_stage(), 4, "the ticks did not cover the whole jump");
        let route = atlas.shortest_gate_route(30_000_001, 30_000_002).expect("the atlas knows the gate");
        assert_eq!(route, [(30_000_002, "SYS-B".to_owned())]);
        let named = |name: &str| log.iter().filter(|r| r["name"] == name).count();
        assert_eq!((named("gate_jump"), named("arbiter"), game.plots.len()), (1, 0, 0), "{log:#?}");
    }

    #[tokio::test(start_paused = true)]
    async fn daemon_route_flies_one_leap_while_its_goal_repeats_the_order_every_tick() {
        let start = [500_000.0, 0.0, 0.0];
        let target = [500_000.0, 0.0, 100_000.0];
        let route = r#"[{"do": "travel", "point": [500000.0, 0.0, 100000.0], "gap": 1500.0}]"#;
        // With an empty capacitor the way begins at sublight speed.
        for (tag, capacitor_mj, flights) in [("route_leap", 250.0, 1), ("route_leap_later", 5.0, 2)] {
            let mut game = LeapGame::new(start, target, 147.0);
            game.capacitor_mj = capacitor_mj;
            let (_, log) = watch_game(&mut game, tag, 160, Some(route)).await;
            assert_eq!((game.engaged.len(), game.refused_flights), (1, 0), "{tag}");
            let left = norm(sub(target, game.position));
            assert!(left < 1_600.0, "{tag}: ended {left:.0} m from the point");
            assert!(game.flown_from.len() >= flights, "{tag}: {:?}", game.flown_from);
            assert_eq!(named(&log, "mission_done"), [json!({"goal_id": "flight"})], "{tag}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn each_flight_is_ordered_once_also_when_the_ship_looks_round_before_it_sets_off() {
        let start = [500_000.0, 0.0, 0.0];
        let stops = [[500_000.0, 0.0, 800.0], [500_000.0, 600.0, 800.0]];
        let to = |point: Vec3| json!({"do": "travel", "point": point, "gap": 100.0});
        // Another step's flight, still under way when the ship should go back to the last stop.
        let away = json!({"x": 540_000.0, "y": 0.0, "z": 0.0, "distance": 50.0});
        let route = json!([
            to(stops[0]),
            to(stops[1]),
            {"do": "call", "command": "fly_to", "arguments": away},
            {"do": "wait", "seconds": 9, "parked_ok": 12},
            to(stops[1]),
        ]);
        for (looks_round_s, blocked) in [(0.0, 0), (4.0, 0), (4.0, 1)] {
            let mut game = LeapGame::new(start, stops[0], 90.0);
            (game.looks_round_s, game.blocked) = (looks_round_s, blocked);
            let tag = format!("looks_round_{looks_round_s}_{blocked}");
            let (_, log) = watch_game(&mut game, &tag, 100, Some(&route.to_string())).await;
            let flights = game.flown_from.len();
            assert_eq!((named(&log, "mission_done").len(), flights), (1, 4 + blocked), "{tag}");
            let ends = [game.flown_from[1 + blocked].1, game.position];
            let left = [0, 1].map(|i| norm(sub(stops[i], ends[i])));
            assert!(left.iter().all(|m| *m < 151.0), "{tag}: ended {left:.0?} m from the stops");
            assert!(left[0] > 110.0, "{tag}: {:.0} m, where the first flight had ended", left[0]);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_goal_whose_flight_is_blocked_again_ends_with_the_reason() {
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [500_000.0, 0.0, 800.0], 90.0);
        game.blocked = usize::MAX;
        let fly = r#"[{"do": "travel", "point": [500000.0, 0.0, 800.0]}]"#;
        let (state, log) = watch_game(&mut game, "blocked_flight", 40, Some(fly)).await;
        let failed = named(&log, "goal_failed");
        assert_eq!((failed.len(), state.goals.len(), game.flown_from.len()), (1, 0, 2), "{log:#?}");
        assert_eq!(failed[0]["error"], "the flight ended blocked: something is in the way");
    }

    #[tokio::test(start_paused = true)]
    async fn a_mission_goes_on_after_the_client_loses_the_server_during_a_cast() {
        let start = [500_000.0, 0.0, 0.0];
        let stops = [[500_000.0, 0.0, 5.0e10], [500_000.0, 3.0e10, 5.0e10]];
        let casts = stops.map(|point| json!({"do": "cast", "point": point, "refuel": false}));
        for (tag, landed) in [("lost_and_landed", true), ("lost_and_broken", false)] {
            let dir = temp_dir(tag);
            put_on_stack(&dir, &json!(casts).to_string());
            let mut game = LeapGame::new(start, stops[0], 0.0);
            game.lost_s = 15.0;
            let lost = Box::pin(watch_session(&mut game, &dir, 60, None)).await.unwrap_err();
            assert!(format!("{lost:#}").contains("No character is in session"), "{lost:#}");
            game.pass(20.0).await;
            game.lost_s = f64::INFINITY;
            assert_eq!((&game.casts[..], game.cast_phase()), (&stops[..1], Some(("formation", 0.0))));
            if !landed {
                game.position = start;
            }
            let (state, log) = Box::pin(watch_session(&mut game, &dir, 120, None)).await.unwrap();
            let _ = std::fs::remove_dir_all(&dir);
            let flown = if landed { vec![stops[0], stops[1]] } else { vec![stops[0], stops[0], stops[1]] };
            assert_eq!((&game.casts, game.position), (&flown, stops[1]), "{tag}: {log:#?}");
            assert_eq!(named(&log, "cast_already_there").len(), usize::from(landed), "{tag}");
            assert_eq!(named(&log, "mission_done").len(), 1, "{tag}: {:?}", state.goals);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn daemon_drops_a_route_out_of_reach_without_moving_the_ship() {
        let start = [500_000.0, 0.0, 0.0];
        let mut game = LeapGame::new(start, [128.0e9, 0.0, 0.0], 0.0);
        let route = r#"[{"do": "travel", "point": [128000000000.0, 0.0, 0.0]}]"#;
        let (state, _) = watch_game(&mut game, "far_route", 12, Some(route)).await;
        assert!(state.goals.is_empty(), "{:?}", state.goals);
        assert_eq!((game.position, game.engaged.len()), (start, 0));
    }

    #[tokio::test(start_paused = true)]
    async fn daemon_tries_a_failed_goal_again_only_when_that_can_help() {
        const MINE: &str = r#"[{"do": "harvest", "kind": "Grist", "stock": 1, "yields": {"Grist": 1}}]"#;
        const SHOOT: &str = r#"[{"do": "kite_drill", "types": ["Frail Mycena"]}]"#;
        const SWITCH: &str = r#"[{"do": "set_module_online", "module": "Leap", "online": false}]"#;
        for (tag, mission, refusal, attempts) in [
            ("nothing_to_mine", MINE, "", 1),
            ("nothing_to_shoot", SHOOT, "", 1),
            ("no_such_module", SWITCH, "no such module", 2),
            ("module_busy", SWITCH, "module busy", 5),
        ] {
            let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
            if mission == SHOOT {
                game.fit_railgun("fire_weapon");
            }
            for _ in 0..10 {
                let refusal = GameError::new(-32000, "game_error", refusal);
                game.mock.push_error("set_module_online", refusal);
            }
            let (state, log) = watch_game(&mut game, tag, 12, Some(mission)).await;
            assert!(state.goals.is_empty(), "{tag}: {:?}", state.goals);
            let named = |name: &str| {
                let named = log.iter().filter(|r| r["name"] == name);
                named.map(|r| r["payload"].clone()).collect::<Vec<_>>()
            };
            let (tries, failed) = (named("goal_error"), named("goal_failed"));
            assert_eq!((tries.len(), failed.len()), (attempts, 1), "{tag}: {tries:#?}");
            assert_eq!(failed[0]["attempts"], attempts, "{tag}");
            assert_eq!(named("mission_done").len(), 0, "{tag}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn the_log_of_a_harvest_tells_a_watch_what_it_brings_and_when_it_ends() {
        use crate::when::{Condition, When};
        let (dir, rock) = (temp_dir("watched"), [500_000.0, 0.0, 0.0]);
        let mut game = LeapGame::new([501_505.0, 0.0, 0.0], rock, 0.0);
        game.rock = Some((rock, 325.0));
        let until = |stock: u32| json!({"do": "harvest", "kind": "Silicate", "stock": stock, "yields": {"Silicate Ore": 1}});
        put_on_stack(&dir, &json!([until(1), until(6)]).to_string());
        let (_, decisions) = Box::pin(watch_session(&mut game, &dir, 60, None)).await.unwrap();
        let log = std::fs::read_to_string(dir.join("watch.ndjson")).unwrap();
        for (condition, text) in [
            (Condition::FirstCut, " pieces cut so far"),
            (Condition::Hold { item: "Silicate Ore".into(), amount: 6.0 }, "the hold has 6 Silicate Ore"),
            (Condition::NothingCutFor { minutes: 0.0 }, "nothing cut for 0 min"),
            (Condition::MissionDone, "mission flight is done"),
            (Condition::RaiderWithin { km: 45.0 }, "last step of flight: execute delegated step harvest (2 of 2)"),
        ] {
            let mut when = When::new(vec![condition], false, None);
            when.begin();
            let news = log.lines().find_map(|line| when.read(line)).map(|news| news.text);
            assert!(news.as_ref().is_some_and(|news| news.contains(text)), "{news:?}, not {text}: {decisions:#?}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_failure_repeats_only_with_the_ship_and_its_surroundings_unchanged() {
        let failure = |error: &str, changes, x_m| GoalFailure {
            attempts: 1,
            started_ms: 0,
            error: error.into(),
            changes,
            position: Some([x_m, 0.0, 0.0]),
        };
        let before = failure("dock target not found", 7, 0.0);
        assert!(failure("dock target not found", 7, 50.0).repeats(&before));
        assert!(!failure("dock target too far", 7, 0.0).repeats(&before), "another error");
        assert!(!failure("dock target not found", 8, 0.0).repeats(&before), "something changed");
        assert!(!failure("dock target not found", 7, 200.0).repeats(&before), "the ship moved");
        for passing in ["module on cooldown", "control_draining", "TooHot", "SystemCheck_JumpFailed_Loading"] {
            let before = failure(passing, 7, 0.0);
            assert!(!failure(passing, 7, 0.0).repeats(&before), "{passing}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn the_daemon_stops_a_client_from_drawing_as_soon_as_the_ship_has_loaded() {
        // What the client does before and after, and how many orders it gets.
        for (before, after, orders) in [("on", "off", 1), ("off", "off", 0), ("always", "always", 1), ("", "", 0)] {
            let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
            (game.drawing, game.jumped_s) = (before, Some(-6.2)); // the ship is nowhere until 2.2 s
            let wait = r#"[{"do": "wait", "seconds": 1, "parked_ok": 12}]"#;
            let (_, log) = watch_game(&mut game, &format!("drawing_{before}"), 40, Some(wait)).await;
            assert_eq!((game.drawing, game.calls.get("set_render_off").map_or(0, |n| *n)), (after, orders));
            assert_eq!(game.calls.contains_key("get_render_off"), !before.is_empty());
            assert_eq!(named(&log, "mission_done").len(), 1, "{before}: {log:#?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn daemon_that_starts_in_the_middle_of_a_leap_lets_it_go() {
        let (mut game, _) = game_with_far_shade();
        game.call("activate_module", json!({"module_id": 102})).await.unwrap();
        game.advance(5.0);
        watch_game(&mut game, "orphan_leap", 3, None).await;
        assert_eq!(game.released.len(), 1);
        assert_eq!(game.refused_flights, 0);
    }

    /// Scripted game that aligns every plot at once and lands every committed cast at `home`.
    struct CastingGame {
        mock: MockClient,
        home: Value,
    }

    impl GhostClient for CastingGame {
        async fn call(&mut self, command: &str, arguments: Value) -> Result<Value> {
            match command {
                "cast_plot" => {
                    self.mock.set_default(
                        "get_cast_status",
                        json!({"arrival": null, "charging": false, "phase": null, "plot": {"aligned": true, "off_rad": 0.0001}}),
                    );
                }
                "cast_commit" => {
                    self.mock.set_default(
                        "get_cast_status",
                        json!({"arrival": {"outcome": "arrived"}, "charging": false, "phase": null, "plot": null}),
                    );
                    self.mock.set_default("get_ship_state", self.home.clone());
                }
                _ => {}
            }
            self.mock.call(command, arguments).await
        }

        fn kept_temperature(&mut self) -> Option<&mut Option<gmind_client::KeptReply>> {
            None
        }

        fn since_landing(&self) -> Option<Duration> {
            None
        }

        fn holds_lease(&self) -> bool {
            self.mock.holds_lease()
        }

        async fn try_claim(&mut self, controller_id: &str, ttl_seconds: u32) -> Result<Value> {
            self.mock.try_claim(controller_id, ttl_seconds).await
        }

        async fn renew(&mut self, ttl_seconds: u32) -> Result<Value> {
            self.mock.renew(ttl_seconds).await
        }

        async fn release(&mut self) -> Result<()> {
            self.mock.release().await
        }

        async fn wait_event(&mut self, names: &[&str], timeout: Duration) -> Result<Option<Value>> {
            self.mock.wait_event(names, timeout).await
        }
    }

    #[tokio::test]
    async fn queued_bingo_home_casts_home_while_the_stack_file_lists_only_other_missions() {
        let dir = temp_dir("bingo_home_cast");
        let survey_path = dir.join("survey.json");
        let home_path = dir.join("home.json");
        std::fs::write(&survey_path, r#"[{"do": "cast", "target_id": 600001}]"#).unwrap();
        std::fs::write(&home_path, r#"[{"do": "cast", "target_id": 600002}]"#).unwrap();

        for (form, home_mission) in [("route", "route".to_owned()), ("file", home_path.display().to_string())] {
            let run_dir = dir.join(form);
            std::fs::create_dir_all(&run_dir).unwrap();
            let log_path = run_dir.join("watch.ndjson");
            let stack_path = run_dir.join("stack.toml");
            crate::stack::save_stack_file(
                &stack_path,
                &crate::stack::StackFile {
                    format: 1,
                    missions: vec![crate::stack::StackFileEntry {
                        id: "survey-1".into(),
                        priority: 2,
                        path: survey_path.display().to_string(),
                        params: BTreeMap::new(),
                    }],
                },
            )
            .unwrap();

            let ship_at = |x: f64| {
                json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 30_000_001, "position": [x, 0.0, 0.0], "speed": 0.0})
            };
            let mut mock = MockClient::new();
            mock.set_default("get_ship_state", ship_at(500_000.0));
            mock.set_default(
                "get_temperature",
                json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
            );
            mock.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
            // 500 kg minus a 170 kg cast is under the 370 kg floor (one 170 kg cast home + 200 kg).
            mock.set_default(
                "get_vitals",
                json!({"hull_hp": 2100.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 257.0, "fuel": 500.0}),
            );
            mock.set_default("list_ships", json!({"ships": []}));
            mock.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
            mock.set_default("get_flight_input", json!({"guided": {"flight": null}}));
            mock.set_default("get_cast_status", json!({"plotted": false}));
            mock.set_default("list_abilities", json!({"ship_powered": true, "modules": []}));
            mock.set_default("list_modules", json!({"modules": []}));
            mock.set_default("list_cargo", json!({"items": []}));
            mock.set_default("list_overview", json!({"objects": []}));
            mock.set_default("list_landmarks", json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}));
            mock.set_default("list_nearby", json!({"objects": []}));
            mock.set_default(
                "get_cast_quote",
                json!({"castable": true, "arrival": 1.0, "fuel_kg": 170.0, "landing_spread": 50.0, "external_k": 2.7}),
            );
            for command in ["cast_plot", "cast_commit", "cast_abort", "stop"] {
                mock.set_default(command, json!({"ok": true}));
            }
            let mut game = CastingGame { mock, home: ship_at(10_000.0) };

            let mut overlay = LocalOverlay::default();
            overlay.fuel.home_system_id = Some(30_000_001);
            overlay.fuel.home_point = Some([10_000.0, 0.0, 0.0]);
            overlay.fuel.home_mission = Some(home_mission);

            let sink = crate::telemetry::LogSink::spawn(&log_path, "gmind-daemon").unwrap();
            let cfg = DaemonConfig {
                stack_file: stack_path,
                control_file: run_dir.join("daemon.control.json"),
                status_file: run_dir.join("daemon.status.json"),
                atlas_path: Some(run_dir.join("atlas.json")),
                overlay_path: None,
                duel_policy_path: None,
                fight_back: false,
                hooks: Vec::new(),
                detour_hook: None,
                render_off: false,
                tick_interval: Duration::ZERO,
                max_ticks: 4,
            };
            run_arbiter_daemon_session(
                &mut game,
                &no_connection,
                &cfg,
                &overlay,
                &RunOptions {
                    external_lease_renewer: true,
                    poll_interval: Duration::ZERO,
                    log: Some(sink.clone()),
                    ..RunOptions::default()
                },
                0,
                EventSignals::new(),
                LeaseHeartbeat::new(),
            )
            .await
            .unwrap();
            sink.flush();
            drop(sink);

            let body = std::fs::read_to_string(&log_path).unwrap();
            let decisions: Vec<String> = body
                .lines()
                .filter_map(|l| serde_json::from_str::<Value>(l).ok())
                .filter(|r| r["kind"] == "decision")
                .map(|r| format!("{} {}", r["name"].as_str().unwrap_or(""), r["payload"]))
                .collect();
            let logged = |name: &str| decisions.iter().any(|d| d.starts_with(name));
            assert!(logged("bingo_home_queued"), "{form}: {decisions:#?}");
            assert!(!logged("goal_removed"), "{form}: {decisions:#?}");
            let status = crate::daemon::read_daemon_status(&cfg.status_file).unwrap().unwrap();
            assert_eq!(
                status.last_event.as_deref(),
                Some("goal_done: bingo-home"),
                "{form}: {decisions:#?}"
            );
            let calls = |command: &str| {
                game.mock.history().iter().filter(|c| c.command == command).count()
            };
            assert_eq!(calls("cast_commit"), 1, "{form}: only the trip home may cast");
            assert_eq!(calls("cast_abort"), 0, "{form}");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
