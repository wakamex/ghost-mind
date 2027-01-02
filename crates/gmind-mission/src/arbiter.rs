//! What the daemon's loop (`session.rs`) works with: the goals, the escape, and the orders that they give.
//!
//! - A goal says at each tick what it wants from the world as it is then: `tick(&ArbiterWorld) -> GoalTick`. The same
//!   goes for the escape ([`EscapeMode`]), whose orders come before all others.
//! - [`arbitrate`] accepts at most one order for each [`ResourceSlot`], so that a flight and a print go on side by side
//!   and the more urgent of two flights wins.
//! - [`ArbiterState`] keeps in `daemon_state.json` only what cannot be seen in the game: the goals, the missions that are
//!   done, batch counts, and the jobs in the machines.


pub use gmind_spec::industry_types::*;

use crate::daemon::{DaemonStatus, now_ms};
use crate::duel::{DuelAction, DuelAssessment, DuelPolicy, InFightLensTracker, WhenAttacked, evaluate_duel_gate};
use crate::exec::combat::{FightMoves, SHOT_MIN_CAP_MJ, shoot_back};
use crate::exec::craft::{collect_output, start_job_with_exact};
use crate::exec::dock::{DropGoods, effective_drop};
use crate::exec::fit::fit_collected;
use crate::exec::harvest::{BackTo, CLEAR_OF_RAIDERS_M, MAX_RETURNS, RAIDERS_LEAVE_WITHIN_S};
use crate::exec::leap::{AT_REST_MPS, LEAPING_MPS};
use crate::exec::nav::{leg_toward, order_flight};
use crate::exec::repair::repair_hull;
use crate::exec::shade::ways_into_shade;
use crate::exec::shell::use_item;
use crate::exec::wreck::{self, NextRound, found_by_then};
use crate::exec::wreck_clock::WreckClock;
use crate::guard::{
    LASER_KILL_RANGE_M, can_cast_away, cast_away, close_armed_attacker_needs_leap_first, far_escape_point,
    leaps_from_a_player, open_range_escape_point, place_aside, should_cast_for_escape, vary_away_escape_point,
};
use crate::mission::{Requirements, mission_sha256};
use crate::policy_fn::{ComeBack, PolicyFn};
use crate::raid::cast_away_s;
use crate::resolve::SHADE_GAP_M;
use crate::runner::{EscapePlace, FailedMission, RunOptions, StepOutcome, execute_step};
use crate::safety::{
    NearbyShipSummary, SafetyLimits, SafetySnapshot, company_in, ensure_certified, evaluate_backup_decision,
    players_in, stays_in_shade,
};
use crate::stack::{HotReloadEvent, StackedMission, load_stack_beside_older};
use crate::step::{FlightTo, MissionStep, ModuleTarget, Right, Step, StepResource, flight_for_old_kind};
use anyhow::{Context, Result};
use ghost_world::cast::ESCAPE_LEAP_MIN_CAP_MJ;
use ghost_world::safety_filter::{
    BACKUP_LEAP_MIN_DISTANCE_M, BackupPlan, BackupPrimitive, ChainState, ProposedAction, RAIDER_COMPANY_RANGE_M,
    RiskEnvelope, SafetyCalibration, SafetyContact, WorldState, chain, evaluate_safety_filter, point_in_hazard_zone,
    point_in_kill_zone,
};
use ghost_world::shapes::{Vec3, dot, norm, sub};
use gmind_client::GhostClient;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};

/// A ship whose charge has not changed for so long gets no power. Over 168,000 looks at one that did, the reading stood
/// still for 25 s at most.
const CHARGE_STANDS_MS: u64 = 60_000;

/// The printer that the daemon makes fuel in.
pub(crate) const FUEL_PRINTER: &str = "type:emergency printer";

/// The last failure of a goal, to tell whether another try can go better.
pub(crate) struct GoalFailure {
    pub attempts: u32,
    /// When the last attempt began (Unix ms).
    pub started_ms: u64,
    pub error: String,
    /// `EventSignals::changes` at the time.
    pub changes: u64,
    pub position: Option<Vec3>,
}

impl GoalFailure {
    /// Whether this is the failure `before` over again, with the ship where it was and nothing new
    /// around it.
    pub(crate) fn repeats(&self, before: &Self) -> bool {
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
    Undock,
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
    /// Emergency escape cast via `guard::cast_away` (300/200 Gm cold open space with auto-refuel,
    /// then safe atlas shades > 1 Gm, then `list_cast_targets`).
    EscapeCast,
    StartCraft {
        machine_key: String,
        recipe_id: u64,
        runs: u32,
        keep: Vec<String>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        exact_runs: bool,
    },
    CollectCraft {
        machine_key: String,
        recipe_id: u64,
        fit: bool,
        #[serde(default)]
        collect_mode: CollectMode,
    },
    /// Jettisons stacks of unwanted bulk goods (for example refine products left behind by a wreck round).
    Jettison {
        item_ids: Vec<Value>,
        goods: Vec<String>,
    },
    /// One run of the unit that repairs the hull.
    RepairHull,
    /// Has that unit stop at the end of its run.
    StopRepair {
        module_id: Value,
    },
    /// Defensive engagement (`lock_target` + `select_target` + `activate_module`), or with a weapon that the pilot
    /// aims, one shot along a lead when the weapon can fire (`fire_weapon`). Only emitted against an attacker that
    /// [`assess_live_duel`] chooses, when `when_attacked` in the overlay says to fight back and the
    /// [`DuelAssessment`] lets it.
    EngageTarget {
        target_ball_id: String,
        weapon_module_id: Value,
    },
    /// Switches guns on for a fight that may come, or off again afterwards.
    SwitchGun {
        module_ids: Vec<Value>,
        online: bool,
    },
    /// Switches fitted online CHISTA module(s) (type 99274) offline once on a newly seen hull.
    SwitchChistaOffline {
        ship_item_id: u64,
        module_ids: Vec<Value>,
    },
    /// A step of a mission that takes the ship, see `runner::execute_step`.
    ExecuteStep {
        step: Box<Step>,
        /// The wrecks that a round leaves out.
        known_wrecks: Vec<String>,
        /// How far the targets of the `kite_drill` that comes after the step may be.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        drill_reach_m: Option<f64>,
        /// Preferred standoff distance (m) of the `kite_drill` that comes after the step.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        drill_standoff_m: Option<f64>,
        /// Whether an armed `kite_drill` appears later in the same mission (attack transit mode).
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        has_following_drill: bool,
        /// Explicit player `pilot_id` targeted by a later `kite_drill` in the same mission.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        next_drill_pilot: Option<u64>,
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
    /// It has to wait for as long as what is around the ship, or the state of the ship, does not allow it.
    Held(String),
    /// The ship cannot do what the goal wants next.
    Failed(String),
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
    pub fitted_leap_id: Option<Value>,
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
    /// Autonomous feral fight-or-leave decision for closing or attacking ferals on this tick.
    pub active_feral_fight: Option<crate::raid::FeralDecision>,
    /// True when an active feral fight broke off (or a hurt ship chose leave under feral fire)
    /// and must escape even when `stands_raiders` would otherwise hold.
    pub feral_must_escape: bool,
}

/// Evaluates by `rule` whether the ship fights back against the active combat attacker (if any),
/// sharing one deterministic attacker-selection and Bayesian posterior update path between the
/// live arbiter loop and offline `wire_replay`. The attacker is a player whom the game has named in a hit on the
/// ship, and with [`WhenAttacked::Fight`] also a stranger who locks or attacks it. A lock is no attack yet: pilots
/// lock to look, to loot or by mistake.
pub fn assess_live_duel(
    policy: Option<&DuelPolicy>,
    rule: WhenAttacked,
    now_ms: u64,
    snap: &SafetySnapshot,
    ws: &WorldState,
    tracker: &InFightLensTracker,
    never_attack: &[u64],
) -> Option<DuelAssessment> {
    let under_combat = !snap.aggressors.is_empty()
        || ws.threats.under_active_fire
        || ws.threats.attacking_me
        || ws.threats.hull_damage_rose
        || tracker.last_attacker_display().is_some();
    if !under_combat {
        return None;
    }

    let has_attacked = |ship: &&NearbyShipSummary| {
        let is_locked_by_stranger = rule == WhenAttacked::Fight && !ship.friend && (ship.targeting_me || ship.attacking_me);
        !ship.npc && (tracker.was_hit_by(&ship.name) || is_locked_by_stranger)
    };
    let attackers: Vec<&NearbyShipSummary> = snap.all_players.iter().filter(has_attacked).collect();
    let ship_choice = attackers.iter().copied().min_by(|a, b| a.distance_m.total_cmp(&b.distance_m));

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
    let mut duel = evaluate_duel_gate(policy, rule, now_ms, attacker_name.as_deref(), attacker_ball_id, hits, range_m, hull_frac);
    // The odds of a duel policy are for one against one, so a defence leaves two who have hit the ship, as it leaves where the
    // policy has no odds.
    let pilots = attackers.len();
    if rule == WhenAttacked::Defend && pilots > 1 && duel.gate_pass {
        (duel.gate_pass, duel.verdict, duel.action) = (false, "escape".into(), DuelAction::Escape);
        duel.reason = format!("{pilots} pilots have hit the ship, and the duel policy's odds are for one against one");
    }
    let refuses = match ship_choice {
        Some(s) if s.empty_hull => Some(format!("target {} is an empty hull", s.ball_id)),
        Some(s) if s.tribe_member => {
            Some(format!("pilot {} is a member of our tribe", s.pilot_id.unwrap_or(0)))
        }
        Some(s) if s.pilot_id.is_some_and(|id| never_attack.contains(&id)) => {
            Some(format!("pilot {} is on never_attack", s.pilot_id.unwrap()))
        }
        Some(s) if !never_attack.is_empty() && s.pilot_id.is_none() => {
            Some(format!("target {}'s pilot_id is not told while never_attack is set", s.ball_id))
        }
        None if !never_attack.is_empty() && duel.gate_pass => {
            Some("attacker is not in list_ships while never_attack is set".into())
        }
        _ => None,
    };
    if let Some(why) = refuses {
        (duel.gate_pass, duel.verdict, duel.action) = (false, "escape".into(), DuelAction::Escape);
        duel.reason = why;
    }
    Some(duel)
}


impl ArbiterWorld {
    /// Whether the ship has power and cannot move, as while its Displacement Shield is up. It can still cast when only
    /// its engine is offline.
    pub(crate) fn is_held_still(&self) -> bool {
        self.ws.ship_powered && self.snap.cannot_move()
    }

    /// Whether a cast could take the ship away.
    pub(crate) fn can_cast_away(&self) -> bool {
        can_cast_away(&self.ws, self.has_cast_gear) && !self.is_held_still()
    }

    /// Whether no player attacks the ship or is a reason to leave, though some may be in view.
    fn no_player_threatens(&self) -> bool {
        self.snap.aggressors.iter().all(|who| who.npc)
            && !self.ws.threats.known_hostile_evade
            && self.snap.stronger.is_empty()
            && !self.snap.danger.as_ref().is_some_and(|danger| danger.must_leave())
    }

    /// Whether a player has the ship in reach, or could have it before a cast that is ordered now has taken it away.
    fn is_reached_before_a_cast(&self, limits: &SafetyLimits) -> bool {
        let players = players_in(&self.ws, &self.snap);
        let comes_in_s = |place| limits.arms.first_comes_in_s(&players, self.ws.pos, place);
        comes_in_s(self.ws.pos) == 0.0 || comes_in_s(self.ws.rests()) < cast_away_s(self.snap.since_landing_s)
    }

    /// Looks up a fitted printer/refinery by normalized machine key (`type:<name>` or `id:<id>`).
    pub fn find_printer(&self, machine_key: &str) -> Option<&IndustrySlot> {
        find_slot(&self.industry, machine_key)
    }

    /// The nearest shade that the ship knows of.
    pub fn nearest_shade_point(&self) -> Option<Vec3> {
        ways_into_shade(&self.ws).first().copied()
    }

    /// The nearest shade that the players around the ship leave safe enough to stay in.
    pub(crate) fn place_to_rest(&self, limits: &SafetyLimits) -> Option<Vec3> {
        let company = company_in(&self.ws, &self.snap, limits);
        let is_safe = |place: &Vec3| company.as_ref().is_none_or(|c| !c.danger_at(*place).must_leave());
        ways_into_shade(&self.ws).into_iter().find(is_safe)
    }
}

/// Level-triggered non-blocking goal kinds lifted from `.gmind` / `.json` missions or direct specs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum GoalKind {
    /// Wait until ship capacitor reaches `target_mj` (yields free printer slots while waiting).
    RechargeCap {
        target_mj: f64,
        /// The charge (MJ) that has not changed since then (Unix ms).
        #[serde(skip)]
        stays: Option<(f64, u64)>,
    },
    /// Hold until `until_ms` (Unix ms), yielding free printer slots while waiting.
    WaitUntil {
        #[serde(default)]
        duration_ms: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        until_ms: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        until: Option<String>,
        /// Whether the ship rests with its main power off meanwhile.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        power_off: bool,
    },
    /// Background craft + collect loop on one onboard printer (`target_batches` runs).
    CraftOrder {
        machine_key: String,
        recipe_id: u64,
        runs: u32,
        /// Original runs requested per batch before facility-cap splitting mutates `runs`.
        #[serde(default)]
        requested_runs: u32,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        keep: Vec<String>,
        target_batches: u32,
        #[serde(default)]
        completed_batches: u32,
        /// Set while a batch this goal started is in the printer. Any other job found there is
        /// collected without counting.
        #[serde(default)]
        batch_started: bool,
        /// How many runs are left for the job after that one, because the game takes only so many at once.
        #[serde(default)]
        rest: u32,
        /// Cumulative runs actually started across all batches of this craft step.
        #[serde(default)]
        runs_made: u32,
        /// Set when any batch of this craft step was trimmed to available cargo stock.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        clipped_to_stock: bool,
        #[serde(default)]
        fit: bool,
        /// When `true`, complete this step once the job is running with all requested runs
        /// (after emptying any finished output already in the machine) instead of waiting to collect.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        leave: bool,
        /// Per-job run cap reported by the facility on a prior batch so subsequent batches send
        /// `runs.min(cap)` directly without paying a rejected `start_job` round-trip.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        facility_cap: Option<u32>,
        /// Pinned `id:<module_id>` of the specific machine currently running/holding this craft's
        /// started batch so multi-machine hulls track the right slot across `Running` -> `Ready`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        active_slot_key: Option<String>,
        /// Write-ahead flag persisted before sending `StartCraft` so a crash mid-call can recover
        /// into `batch_started` (if the printer took the job) or fail `outcome_unknown` (never double-start).
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        in_flight: bool,
        /// Set in memory by `ArbiterState::load` when `in_flight` was still true on disk after a crash.
        #[serde(skip)]
        recovered_in_flight: bool,
    },
    /// Level-triggered wait/collect until all fitted onboard printers are idle.
    FinishOrders {
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        jettison_uncollectable: bool,
        /// Machines skipped because their finished output exceeds the largest cargo container aboard.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        skipped_machines: Vec<String>,
        /// Machines whose other-character job has already been logged once by this step.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        logged_other_machines: Vec<String>,
    },
    /// Everything that takes the ship, which `runner::execute_step` sees through.
    DelegatedStep {
        step: Box<Step>,
        #[serde(default)]
        completed: bool,
        /// When a wreck round that repeats flies again, once the first one is over.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        next: Option<NextRound>,
        /// How far it had come when it was last interrupted (`exec::Progress`), and for a jump the system that it leaves.
        #[serde(default, skip_serializing_if = "Value::is_null")]
        progress: Value,
        /// Write-ahead flag persisted before dispatching non-idempotent cost steps (`can_put`,
        /// `laid_cast`, `detach_section`, etc.) so a crash mid-step ends `outcome_unknown`.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        in_flight: bool,
        /// Set in memory by `ArbiterState::load` when `in_flight` was still true on disk after a crash.
        #[serde(skip)]
        recovered_in_flight: bool,
    },
    /// Ordered sequence of level-triggered sub-goals lifted from a mission file.
    Sequence {
        steps: Vec<GoalKind>,
        #[serde(default)]
        cursor: usize,
    },
}

impl GoalKind {
    /// Resets a completed goal back to step 0 for the next round of a repeating mission.
    pub fn reset_for_repeat(&mut self) {
        match self {
            GoalKind::RechargeCap { stays, .. } => *stays = None,
            GoalKind::WaitUntil { until_ms, .. } => *until_ms = None,
            GoalKind::CraftOrder {
                runs,
                requested_runs,
                completed_batches,
                batch_started,
                rest,
                runs_made,
                clipped_to_stock,
                active_slot_key,
                ..
            } => {
                if *requested_runs > 0 {
                    *runs = *requested_runs;
                }
                *completed_batches = 0;
                *batch_started = false;
                *rest = 0;
                *runs_made = 0;
                *clipped_to_stock = false;
                *active_slot_key = None;
            }
            GoalKind::FinishOrders { .. } => {}
            GoalKind::DelegatedStep { completed, progress, .. } => {
                *completed = false;
                *progress = Value::Null;
            }
            GoalKind::Sequence { steps, cursor } => {
                *cursor = 0;
                for s in steps {
                    s.reset_for_repeat();
                }
            }
        }
    }
}

/// Active coordinator switch request attached to an [`ActiveGoal`] so the mission pauses cleanly
/// at its next script-marked safe point, between steps, or when its `switch_wait_s` limit expires
/// (never mid-Leap or mid-cast).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingSwitch {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub to_job: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    pub requested_ms: u64,
    pub until_ms: u64,
    /// `goal.steps_done()` when the switch request arrived, used to detect crossing a step boundary.
    #[serde(default)]
    pub at_step: usize,
    /// True once the owning script explicitly called `safe_point()`.
    #[serde(default)]
    pub script_safe_point: bool,
    /// Trigger that initiated pausing (`"safe_point"`, `"between_steps"`, or `"limit"`), set once
    /// gmind starts waiting for the ship to reach a safe parked state before emitting `mission_paused`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stopped_at: Option<String>,
    /// Safe action chosen to secure the ship before finalizing the pause.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub safe_action: Option<String>,
    /// Clock timestamp (ms) when securing the ship for pause began, bounding wait duration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub securing_since_ms: Option<u64>,
    /// Best distance (in decimeters) reached toward rest shade during pause securing.
    #[serde(default, skip_serializing)]
    pub securing_best_shade_dm: Option<i64>,
    /// Last clock timestamp (ms) when securing made closing progress toward rest shade.
    #[serde(default, skip_serializing)]
    pub securing_progress_ms: Option<u64>,
}

/// Result of recording a script-marked `safe_point()` check against active goals.
#[derive(Debug, Default)]
pub(crate) struct SafePointMark {
    pub switch_requested: bool,
    pub to_job: Option<String>,
    pub reason: Option<String>,
    pub changed: bool,
}

/// One prioritized active goal tracked by the arbiter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActiveGoal {
    /// Optional correlation retained across daemon reconnects and supervised restarts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assignment_id: Option<String>,
    /// Unique order id when submitted by a `gmind run` script (stored before step 0 so no order flies twice).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub order_id: Option<String>,
    /// Owning script id when submitted by a `gmind run` script.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub script_id: Option<String>,
    pub id: String,
    pub priority: u8,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mission_sha256: Option<String>,
    /// True for background craft goals that survive non-attack foreground drops.
    #[serde(default)]
    pub background: bool,
    /// What the ship has to have before the mission begins, until it is known to have that.
    #[serde(default, skip_serializing_if = "Requirements::is_empty")]
    pub requires: Requirements,
    /// How many players may be near the ship as long as they stay where they are, by the steps that say so (`parked_ok`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub parked_ok: BTreeMap<usize, usize>,
    /// Runtime least-privilege scopes declared by the mission (`allow.scopes`), enforced at the
    /// `GuardedClient` boundary while the mission executes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed_scopes: Vec<String>,
    /// Mission-scoped `when_attacked` override active only while this mission flies (never persisted
    /// to `daemon_state.json`, so restarts never carry stale fight settings).
    #[serde(skip)]
    pub when_attacked: Option<WhenAttacked>,
    /// Mission-scoped `max_death_chance` override active only while this mission flies (never
    /// persisted to `daemon_state.json`, so restarts never carry stale risk limits).
    #[serde(skip)]
    pub max_death_chance: Option<f64>,
    /// Optional mission-level time in seconds (default 180, 0 is off) that an unarmed ship would go on with its work
    /// while raiders close in, by which it works out whether to leave before they open fire.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raider_outlook_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loot_kills: Option<gmind_spec::kills::LootKills>,
    /// Optional mission-level chance (default 0.10, 1 is off) of losing its cast gear by then above which such a ship
    /// leaves them too.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_gear_loss_chance: Option<f64>,
    /// Additional avoid zones carried by this mission (merged with `overlay.toml` while it runs).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub avoid_zones: Vec<crate::overlay::AvoidZone>,
    /// When true, lets an explicit rescue order take over from `EscapeMode` (while still yielding
    /// to manual `owner_held` control and hard anti-star safety).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub override_escape: bool,
    /// When true, raises a fitted Displacement Shield if this mission fails (or ends as stuck).
    #[serde(default)]
    pub shield_on_failure: bool,
    /// Optional mission-level fuel reserve (kg, >= 0.0) replacing `overlay.fuel.escape_reserve_kg`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fuel_reserve_kg: Option<f64>,
    /// Optional mission-level return-cast count (including 0) replacing `overlay.fuel.estimate_return_casts`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub return_casts: Option<u32>,
    /// Optional mission-level Shell injury limit (`None` = survivable default; `Some(n)` = accept
    /// up to `n` new Shell injuries while the Shell survives).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_shell_injuries: Option<f64>,
    /// Optional mission-supplied Python override function run on the ship when strangers are present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub on_stranger: Option<PolicyFn>,
    /// Optional mission-supplied Python override function run on the ship to decide escapes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub on_escape: Option<PolicyFn>,
    /// Optional coordinator check-in interval in seconds (default 120 s = 2 minutes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub check_in_every_s: Option<f64>,
    /// Optional number of consecutive flat check-ins before ending the mission as stuck (default 3).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stuck_after_check_ins: Option<u32>,
    /// Optional maximum seconds to reach the next safe stopping point after a coordinator switch
    /// request (default 300 s = 5 minutes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub switch_wait_s: Option<f64>,
    /// Optional number of online Leap engines to keep when trimming spare Leaps (`None` = keep 1
    /// when unboosted, or all booster-linked Leaps).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_online_leaps: Option<usize>,
    /// Active coordinator switch request waiting for a safe stopping point or switch-wait limit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pending_switch: Option<PendingSwitch>,
    /// True when this goal holds permission to engage players (`Right::AttackPlayer`, plus
    /// `Right::Fire` for remote co-pilots, or an owner-authored local stack mission). Governs
    /// whether `on_stranger`/`on_escape` may execute `PolicyDecision::Fight`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub allow_attack_player: bool,
    /// True while a script cancellation is waiting for an already-committed cast of this goal to
    /// abort or finish landing before recording its terminal `"cancelled"` outcome.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub cancelling: bool,
    /// Whether a step of this mission has run in the home system, as on a round trip.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub was_home: bool,
    /// Container `ball_id` created by the most recent `Step::CanPut` in this goal, persisted in
    /// `daemon_state.json` so a later `Step::CanTake` without `ball_id` recovers it across daemon
    /// restarts or supervised swaps.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_can_ball_id: Option<String>,
    /// The Sections that this mission's last `Step::MergeSection` brought, persisted so that later
    /// steps with `merged: true` name them across daemon restarts.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub merged_section_ids: Vec<u64>,
    /// The Section that this mission's last `Step::DeliverSection` attached, persisted so that
    /// later `install` and `install_exterior` steps with `delivered: true` name it across daemon
    /// restarts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delivered_section_id: Option<u64>,
    pub goal: GoalKind,
}

impl ActiveGoal {
    /// True when this goal explicitly sets a mission-level fuel reserve or return-cast count.
    pub fn has_fuel_override(&self) -> bool {
        self.fuel_reserve_kg.is_some() || self.return_casts.is_some()
    }

    /// True when this goal has jettisoned a container (`last_can_ball_id` set) and still has a
    /// remaining `Step::CanTake { ball_id: None }` step waiting to collect it before another
    /// `Step::CanPut` replaces it.
    pub(crate) fn has_pending_can_handoff(&self) -> bool {
        if self.last_can_ball_id.is_none() {
            return false;
        }
        for step in self.steps().iter().skip(self.steps_done()) {
            let GoalKind::DelegatedStep { step, completed, .. } = step else {
                continue;
            };
            if *completed {
                continue;
            }
            match step.as_ref() {
                Step::CanTake { ball_id: None } => return true,
                Step::CanPut { .. } => return false,
                _ => {}
            }
        }
        false
    }

    /// Non-blocking per-tick evaluation of this goal against live `ArbiterWorld`.
    pub fn tick(&mut self, world: &ArbiterWorld) -> GoalTick {
        if self.cancelling {
            return GoalTick::Blocked("cancelling while cast continues".into());
        }
        // If the final step already finished before a switch pause took effect, let the goal
        // retire cleanly as Done rather than pausing an already-completed order.
        if self.completed_steps_count() < self.steps().len() && self.should_block_for_switch() {
            return GoalTick::Blocked("pausing for coordinator switch".into());
        }
        if !self.requires.is_empty() {
            return GoalTick::Blocked("what it requires of the ship is not checked yet".into());
        }
        let arbiter_prio = self.priority.saturating_add(1).max(2);
        tick_goal_kind_inner(
            &self.id,
            arbiter_prio,
            &mut self.goal,
            world,
            self.pending_switch.is_some(),
        )
    }

    /// Number of steps completed so far, counting a `DelegatedStep` whose `completed` flag has
    /// already been set before the next `tick_goal_kind` advances the sequence cursor.
    pub(crate) fn completed_steps_count(&self) -> usize {
        let base = self.steps_done();
        let current_done = matches!(
            current_step(&self.goal),
            Some(GoalKind::DelegatedStep { completed: true, .. })
        );
        if current_done {
            (base + 1).min(self.steps().len())
        } else {
            base.min(self.steps().len())
        }
    }

    /// True when an active coordinator switch request should prevent launching any further step
    /// (already securing the ship, script marked a safe point, or crossed a step boundary awaiting
    /// `watch_switch_pause` safety evaluation).
    pub(crate) fn should_block_for_switch(&self) -> bool {
        let Some(sw) = &self.pending_switch else {
            return false;
        };
        if self.completed_steps_count() >= self.steps().len() {
            return false;
        }
        sw.stopped_at.is_some()
            || sw.script_safe_point
            || self.completed_steps_count() > sw.at_step
    }

    /// True when this goal's current step can plot or commit a cast.
    pub(crate) fn current_step_may_cast(&self) -> bool {
        matches!(
            current_step(&self.goal),
            Some(GoalKind::DelegatedStep { step, .. })
                if matches!(
                    step.as_ref(),
                    Step::Cast { .. }
                        | Step::LaidCast { .. }
                        | Step::DuoCast { .. }
                        | Step::Jump { .. }
                        | Step::Flight(FlightTo::Home { .. })
                        | Step::StaticCast { .. }
                        | Step::Extract { .. }
                )
        )
    }

    /// Whether it has more to do than to work the machines, or has to do that where the ship is. Until then no mission
    /// after it may take the ship elsewhere.
    pub(crate) fn needs_ship(&self) -> bool {
        if self.cancelling {
            return !self.background;
        }
        let is_for_machines = |step: &GoalKind| matches!(step, GoalKind::CraftOrder { .. } | GoalKind::FinishOrders { .. });
        let mut left = self.steps().iter().enumerate().skip(self.steps_done());
        !self.background && left.any(|(at, step)| !is_for_machines(step) || self.parked_ok.contains_key(&at))
    }

    /// Whether one of its steps may throw goods out of the hold.
    pub(crate) fn throws_out(&self) -> bool {
        let throws = |step: &GoalKind| {
            matches!(step, GoalKind::DelegatedStep { step, .. } if step.rights().contains(&Right::Jettison))
        };
        self.steps().iter().any(throws)
    }

    /// Whether it is at a step that comes back for as long as it is on the stack.
    pub(crate) fn repeats(&self) -> bool {
        matches!(current_step(&self.goal), Some(GoalKind::DelegatedStep { step, .. }) if step.repeats())
    }

    /// Whether every step of its mission has already completed.
    pub(crate) fn is_finished(&self) -> bool {
        self.steps_done() + 1 >= self.steps().len()
            && matches!(current_step(&self.goal), Some(GoalKind::DelegatedStep { completed: true, .. }))
    }

    /// Whether the currently active step is the final non-repeating step of this mission.
    pub(crate) fn is_on_last_step(&self) -> bool {
        self.steps_done() + 1 >= self.steps().len() && !self.repeats()
    }

    /// Its next round, once it has flown one.
    pub(crate) fn next_round(&self) -> Option<&NextRound> {
        match current_step(&self.goal) {
            Some(GoalKind::DelegatedStep { next, .. }) => next.as_ref(),
            _ => None,
        }
    }

    /// Before its first round, takes up the next one of the same mission, which was on the stack before. Returns whether there
    /// is one in this system that is not due yet.
    pub(crate) fn takes_up(&mut self, rounds: &BTreeMap<String, NextRound>, solar_system_id: u64) -> bool {
        let same = self.mission_sha256.as_ref().and_then(|sha| rounds.get(sha));
        let booked = same.filter(|next| next.solar_system_id == solar_system_id && now_ms() < next.due_ms);
        match current_step_mut(&mut self.goal) {
            Some(GoalKind::DelegatedStep { step, next: next @ None, .. }) if step.repeats() => *next = booked.cloned(),
            _ => return false,
        }
        booked.is_some()
    }

    /// Where it brings the ship when its last round had to end early and the ship has not come home from it yet.
    pub(crate) fn way_home(&self) -> Option<Vec3> {
        let Some(GoalKind::DelegatedStep { step, next: Some(next), .. }) = current_step(&self.goal) else { return None };
        let Step::WreckRound { return_to, .. } = &**step else { return None };
        return_to.filter(|_| next.ended_early.is_some())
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

    /// The steps of its mission.
    pub(crate) fn steps(&self) -> &[GoalKind] {
        match &self.goal {
            GoalKind::Sequence { steps, .. } => steps,
            step => std::slice::from_ref(step),
        }
    }

    /// Whether its trip is still to begin, so that it can be held until the fuel for all of it is there. A wait with the
    /// power off before the trip is none of it, and is not held itself: no fuel is printed until it ends.
    pub(crate) fn is_before_departure(&self) -> bool {
        !current_step(&self.goal).is_some_and(GoalKind::waits_dark)
            && self.steps().iter().take(self.steps_done()).all(GoalKind::waits_dark)
    }
}

impl GoalKind {
    /// Whether it is a wait with the ship's main power off.
    fn waits_dark(&self) -> bool {
        matches!(self, GoalKind::WaitUntil { power_off: true, .. })
    }

    /// What a mission calls this step.
    fn name(&self) -> &'static str {
        match self {
            GoalKind::RechargeCap { .. } => "recharge",
            GoalKind::WaitUntil { .. } => "wait",
            GoalKind::CraftOrder { .. } => "craft",
            GoalKind::FinishOrders { .. } => "finish_orders",
            GoalKind::DelegatedStep { step, .. } => step.kind(),
            GoalKind::Sequence { .. } => "steps",
        }
    }
}

/// What has come of missions that are flown without the daemon, which tells its log of it instead.
#[derive(Default)]
pub(crate) struct Outcome {
    /// The steps that are done, in the order in which they ended.
    pub steps: Vec<StepOutcome>,
    /// What the step that each goal is at has found so far.
    found: HashMap<String, Value>,
    pub failed: Vec<FailedMission>,
    /// What the stack file has changed.
    pub reloads: Vec<HotReloadEvent>,
    /// How often the ship had to get away from a danger.
    pub escapes: u64,
}

impl Outcome {
    /// Records completed step outcomes for `goal.steps()[before..now]`.
    pub fn complete_steps(&mut self, goal: &ActiveGoal, before: usize, now: usize) {
        for step in &goal.steps()[before..now] {
            let detail = self.found.remove(&goal.id).unwrap_or_default();
            let (mission, step, status) = (goal.id.clone(), step.name().into(), "ok".into());
            self.steps.push(StepOutcome { mission, index: self.steps.len(), step, status, detail });
        }
    }

    /// Asks a goal for its orders, and keeps what those of its steps that are done have found.
    pub fn tick(&mut self, goal: &mut ActiveGoal, world: &ArbiterWorld) -> GoalTick {
        let before = goal.steps_done();
        let told = goal.tick(world);
        let now = if told == GoalTick::Done { goal.steps().len() } else { goal.steps_done() };
        self.complete_steps(goal, before, now);
        told
    }

    /// Keeps what an order of a goal has found.
    pub fn found(&mut self, goal_id: &str, found: &Value) {
        self.found.insert(goal_id.to_owned(), found.clone());
    }

    /// Books that a mission ends before it is done.
    pub fn give_up(&mut self, goal: &ActiveGoal, why: &str) {
        let (at, steps) = (goal.steps_done(), goal.steps());
        let step = steps.get(at).map_or("", GoalKind::name);
        let error = format!("step {} of {} ({step}): {why}", at + 1, steps.len());
        self.failed.push(FailedMission { mission: goal.id.clone(), error });
    }
}

#[cfg(test)]
fn tick_goal_kind(goal_id: &str, priority: u8, kind: &mut GoalKind, world: &ArbiterWorld) -> GoalTick {
    tick_goal_kind_inner(goal_id, priority, kind, world, false)
}

fn tick_goal_kind_inner(
    goal_id: &str,
    priority: u8,
    kind: &mut GoalKind,
    world: &ArbiterWorld,
    stop_at_step_boundary: bool,
) -> GoalTick {
    let needs_ship = !matches!(kind, GoalKind::CraftOrder { .. } | GoalKind::FinishOrders { .. } | GoalKind::Sequence { .. });
    if world.ship_is_busy && needs_ship {
        return GoalTick::Blocked("another goal's step has the ship".into());
    }
    match kind {
        GoalKind::RechargeCap { target_mj, stays } => {
            let (charge, most) = (world.snap.capacitor, world.snap.capacitor_capacity);
            if charge >= *target_mj {
                return GoalTick::Done;
            }
            if most > 0.0 && *target_mj > most {
                return GoalTick::Failed(format!("the ship cannot hold {target_mj:.1} MJ, but {most:.1} MJ at most"));
            }
            let (_, since_ms) = stays.take_if(|(before, _)| *before == charge).unwrap_or((charge, world.now_ms));
            if world.now_ms.saturating_sub(since_ms) >= CHARGE_STANDS_MS {
                return GoalTick::Failed(format!("the ship does not charge, and stays at {charge:.1} MJ"));
            }
            *stays = Some((charge, since_ms));
            GoalTick::Blocked(format!("recharging capacitor {charge:.1}/{target_mj:.1} MJ"))
        }
        GoalKind::WaitUntil {
            duration_ms,
            until_ms,
            reason,
            ..
        } => {
            let deadline = *until_ms.get_or_insert_with(|| world.now_ms.saturating_add(*duration_ms));
            if world.now_ms >= deadline {
                GoalTick::Done
            } else {
                let left = deadline.saturating_sub(world.now_ms) as f64 / 1000.0;
                match reason.as_deref() {
                    Some(why) => GoalTick::Blocked(format!("waiting {left:.1} s ({why})")),
                    None => GoalTick::Blocked(format!("waiting {left:.1} s")),
                }
            }
        }
        GoalKind::CraftOrder {
            machine_key,
            recipe_id,
            runs,
            requested_runs,
            keep,
            target_batches,
            completed_batches,
            batch_started,
            rest,
            runs_made,
            clipped_to_stock,
            fit,
            leave,
            facility_cap,
            active_slot_key,
            in_flight,
            recovered_in_flight,
        } => {
            if *completed_batches >= *target_batches {
                return GoalTick::Done;
            }
            let lookup_key = if *batch_started || *recovered_in_flight {
                active_slot_key.as_deref().unwrap_or(machine_key.as_str())
            } else {
                machine_key.as_str()
            };
            let Some(slot) = world.find_printer(lookup_key) else {
                return GoalTick::Failed(format!("the ship has no machine \"{machine_key}\""));
            };
            let chosen_key = if machine_key.starts_with("id:") || slot.module_id.is_null() {
                machine_key.clone()
            } else {
                slot.slot_key()
            };
            if *recovered_in_flight {
                *in_flight = false;
                *recovered_in_flight = false;
                if matches!(slot.state, IndustryJobState::Running | IndustryJobState::Ready)
                    && slot.started_by_you
                    && slot.recipe_id.is_none_or(|r| r == *recipe_id)
                {
                    // The game accepted `start_job` before the daemon died: adopt the live job
                    // rather than starting a second one.
                    *batch_started = true;
                    *active_slot_key = Some(chosen_key.clone());
                    if *leave {
                        *completed_batches = *target_batches;
                        return GoalTick::Done;
                    }
                } else {
                    return GoalTick::Failed(format!(
                        "outcome_unknown: daemon restarted while start_job (recipe {recipe_id}) was in flight on {machine_key} and printer is idle"
                    ));
                }
            }
            // Only what this goal has made is fitted, and not under a step that flies the ship.
            let fit = *fit && *batch_started;
            match slot.state {
                IndustryJobState::Ready if !slot.started_by_you => {
                    let product = slot
                        .job_product
                        .as_deref()
                        .map(|p| format!(" ({p})"))
                        .unwrap_or_default();
                    GoalTick::Failed(format!(
                        "cannot print on {} ({chosen_key}): machine holds a finished job{product} started by another character",
                        slot.type_name
                    ))
                }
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
                            machine_key: chosen_key.clone(),
                            recipe_id,
                            fit,
                            collect_mode: CollectMode::DeliverSection,
                        },
                        reason: format!("collect ready recipe {recipe_id} on {chosen_key}"),
                    }])
                }
                IndustryJobState::Running => {
                    if *leave && *batch_started {
                        let req = if *requested_runs > 0 { *requested_runs } else { *runs }
                            .saturating_mul((*target_batches).max(1));
                        if *runs_made >= req && !*clipped_to_stock && *rest == 0 {
                            *completed_batches = *target_batches;
                            return GoalTick::Done;
                        }
                        return GoalTick::Failed(format!(
                            "{}started only {runs_made} of {req} requested runs on {machine_key}",
                            crate::exec::craft::CRAFT_LEAVE_SHORT_PREFIX
                        ));
                    }
                    GoalTick::Blocked(format!("printer {chosen_key} busy"))
                }
                IndustryJobState::Idle => {
                    if let Some(ref hold) = world.craft_held_reason {
                        return GoalTick::Held(format!("craft held: {hold}"));
                    }
                    let send_runs = facility_cap
                        .filter(|&cap| cap > 0)
                        .map_or(*runs, |cap| (*runs).min(cap));
                    GoalTick::Propose(vec![CommandProposal {
                        priority,
                        goal_id: goal_id.to_owned(),
                        resource: slot.resource(),
                        command: ShipCommand::StartCraft {
                            machine_key: chosen_key.clone(),
                            recipe_id: *recipe_id,
                            runs: send_runs,
                            keep: keep.clone(),
                            exact_runs: *leave,
                        },
                        reason: format!(
                            "start craft recipe {recipe_id} x{send_runs} on {chosen_key} ({}/{target_batches})",
                            *completed_batches + 1
                        ),
                    }])
                }
            }
        }
        GoalKind::FinishOrders {
            jettison_uncollectable,
            skipped_machines,
            ..
        } => {
            let is_skipped = |k: &String, s: &IndustrySlot| {
                if !s.started_by_you {
                    return true;
                }
                let mid = s.module_id.to_string();
                skipped_machines.iter().any(|sk| sk == k || sk == &mid)
            };
            if let Some((key, slot)) = world
                .industry
                .iter()
                .find(|(k, s)| s.state == IndustryJobState::Ready && !is_skipped(k, s))
            {
                let collect_mode = if *jettison_uncollectable {
                    CollectMode::JettisonUncollectable
                } else {
                    CollectMode::DeliverSection
                };
                return GoalTick::Propose(vec![CommandProposal {
                    priority,
                    goal_id: goal_id.to_owned(),
                    resource: slot.resource(),
                    command: ShipCommand::CollectCraft {
                        machine_key: key.clone(),
                        recipe_id: slot.recipe_id.unwrap_or(0),
                        fit: false,
                        collect_mode,
                    },
                    reason: format!("finish_orders collect ready output on {}", slot.type_name),
                }]);
            }
            if world
                .industry
                .iter()
                .any(|(k, s)| s.state == IndustryJobState::Running && !is_skipped(k, s))
            {
                return GoalTick::Blocked("waiting for running industry jobs".into());
            }
            GoalTick::Done
        }
        GoalKind::DelegatedStep {
            step,
            completed,
            next,
            progress,
            in_flight,
            recovered_in_flight,
        } => {
            if *completed {
                return GoalTick::Done;
            }
            if *recovered_in_flight {
                *in_flight = false;
                *recovered_in_flight = false;
                return GoalTick::Failed(format!(
                    "outcome_unknown: daemon restarted while non-idempotent step `{}` was in flight",
                    step.kind()
                ));
            }
            if matches!(**step, Step::Jump { .. }) {
                // The ship is through once it is in another system, however the last try has ended.
                let here = world.snap.solar_system_id;
                if here != 0 && progress.is_null() {
                    *progress = json!(here);
                } else if here != 0 && *progress != here {
                    return GoalTick::Done;
                }
                let verdict = evaluate_safety_filter(&world.ws, &ProposedAction::Jump, &SafetyCalibration::default());
                if let Err(refused) = ensure_certified("jump", verdict) {
                    return GoalTick::Held(refused.to_string());
                }
            }
            let resource = match step.resource() {
                StepResource::CargoTransfer => ResourceSlot::CargoTransfer,
                StepResource::ShipSystem => ResourceSlot::ShipSystem,
                StepResource::CastSlot => ResourceSlot::CastSlot,
                StepResource::HullMotion => ResourceSlot::HullMotion,
            };
            let ended_early = next.as_ref().is_some_and(|next| next.ended_early.is_some());
            let (step, reason) = match step.way_home().filter(|_| ended_early) {
                Some(home) => (Box::new(home), "bring the ship home from a round that ended early".into()),
                None => (step.clone(), format!("execute delegated step {}", step.label())),
            };
            GoalTick::Propose(vec![CommandProposal {
                priority,
                goal_id: goal_id.to_owned(),
                resource,
                command: ShipCommand::ExecuteStep {
                    step,
                    known_wrecks: next.as_ref().map(|next| next.known.clone()).unwrap_or_default(),
                    drill_reach_m: None,
                    drill_standoff_m: None,
                    has_following_drill: false,
                    next_drill_pilot: None,
                },
                reason,
            }])
        }
        GoalKind::Sequence { steps, cursor } => {
            while *cursor < steps.len() {
                match tick_goal_kind_inner(
                    goal_id,
                    priority,
                    &mut steps[*cursor],
                    world,
                    stop_at_step_boundary,
                ) {
                    GoalTick::Done => {
                        *cursor += 1;
                        if stop_at_step_boundary && *cursor < steps.len() {
                            return GoalTick::Blocked("pausing for coordinator switch".into());
                        }
                    }
                    mut other => {
                        // If a craft or finish_orders step is followed by an explicit
                        // `install { from_module }` on the same machine (needs no cargo space) or
                        // a `deliver_section` / `jettison_section` step (before another craft on
                        // the same machine), adjust CollectCraft's collect_mode accordingly.
                        if let GoalTick::Propose(proposals) = &mut other {
                            let cur_craft = match &steps[*cursor] {
                                GoalKind::CraftOrder {
                                    machine_key,
                                    recipe_id,
                                    batch_started,
                                    ..
                                } => Some((machine_key.as_str(), Some((*recipe_id, *batch_started)))),
                                GoalKind::FinishOrders { .. } => Some(("", None)),
                                _ => None,
                            };
                            if let Some((cur_key, craft_meta)) = cur_craft {
                                let matches_machine = |target: &ModuleTarget| {
                                    if cur_key.is_empty() {
                                        return true;
                                    }
                                    let target_key = module_target_machine_key(target);
                                    if cur_key == target_key {
                                        return true;
                                    }
                                    match (world.find_printer(cur_key), world.find_printer(&target_key)) {
                                        (Some(a), Some(b)) => a.module_id == b.module_id,
                                        _ => false,
                                    }
                                };
                                let mut next_mode: Option<CollectMode> = None;
                                for later in &steps[*cursor + 1..] {
                                    match later {
                                        GoalKind::CraftOrder { machine_key, .. }
                                            if cur_key.is_empty() || machine_key == cur_key =>
                                        {
                                            break;
                                        }
                                        GoalKind::DelegatedStep { step, .. } => match step.as_ref() {
                                            Step::Install {
                                                from_module: Some(from),
                                                ..
                                            } if matches_machine(from) => {
                                                // Only skip collect_output when this craft step
                                                // started the ready job itself. A pre-existing
                                                // ready job (even with the same recipe_id) must
                                                // still be cleared first so the step never counts
                                                // a job it did not start.
                                                let ready_is_ours =
                                                    craft_meta.is_some_and(|(_, started)| started);
                                                if ready_is_ours {
                                                    next_mode = Some(CollectMode::LeaveInMachine);
                                                }
                                                break;
                                            }
                                            Step::DeliverSection { module, .. }
                                                if matches_machine(module) =>
                                            {
                                                if craft_meta.is_none_or(|(_, started)| started) {
                                                    next_mode = Some(CollectMode::HandoffSection);
                                                }
                                                break;
                                            }
                                            Step::Call { command, .. }
                                                if matches!(
                                                    command.as_str(),
                                                    "deliver_section" | "jettison_section"
                                                ) =>
                                            {
                                                if craft_meta.is_none_or(|(_, started)| started) {
                                                    next_mode = Some(CollectMode::HandoffSection);
                                                }
                                                break;
                                            }
                                            _ => {}
                                        },
                                        _ => {}
                                    }
                                }
                                if let Some(mode) = next_mode {
                                    for proposal in proposals.iter_mut() {
                                        if let ShipCommand::CollectCraft { collect_mode, .. } =
                                            &mut proposal.command
                                        {
                                            *collect_mode = mode;
                                        }
                                    }
                                }
                            }
                        }
                        // A travel before a drill is over once its target is within the drill's reach;
                        // a transit step (such as go_home) before a later drill ends loosely / on target sight.
                        let then = steps.get(*cursor + 1);
                        let is_step = matches!(steps[*cursor], GoalKind::DelegatedStep { .. });
                        if let (true, GoalTick::Propose(proposals)) = (is_step, &mut other) {
                            let (reach_m, standoff_m) = match then {
                                Some(GoalKind::DelegatedStep { step, .. }) => {
                                    (step.drill_reach_m(), step.drill_standoff_m())
                                }
                                _ => (None, None),
                            };
                            let (mut later_drill, mut later_pilot) = (false, None);
                            for later in &steps[*cursor + 1..] {
                                if let GoalKind::DelegatedStep { step, .. } = later {
                                    if step.is_attack_drill() {
                                        later_drill = true;
                                    }
                                    if later_pilot.is_none() {
                                        later_pilot = step.drill_pilot();
                                    }
                                }
                            }
                            for proposal in proposals {
                                if let ShipCommand::ExecuteStep {
                                    drill_reach_m,
                                    drill_standoff_m,
                                    has_following_drill,
                                    next_drill_pilot,
                                    ..
                                } = &mut proposal.command
                                {
                                    *drill_reach_m = reach_m;
                                    *drill_standoff_m = standoff_m;
                                    *has_following_drill |= later_drill;
                                    if next_drill_pilot.is_none() {
                                        *next_drill_pilot = later_pilot;
                                    }
                                }
                            }
                        }
                        return other;
                    }
                }
            }
            GoalTick::Done
        }
    }
}

pub(crate) fn should_use_leap(world: &ArbiterWorld, dist_m: f64) -> bool {
    if dist_m < BACKUP_LEAP_MIN_DISTANCE_M
        || !world.ws.ship_params.has_online_leap
        || world.fitted_leap_id.is_none()
    {
        return false;
    }
    let sunlit = !world.snap.is_shaded(ghost_world::SHADOW_TEMP_K);
    let resume_mj = crate::exec::nav::leap_resume_cap_mj_with_drain(
        dist_m,
        world.ws.ship_params.leap_speed_mps,
        world.ws.cap_max_mj,
        sunlit,
        world.ws.ship_params.leap_cap_drain_mw,
    );
    world.ws.cap_mj + 0.5 >= resume_mj
}

/// Progress tracker for an active `EscapeMode::last_escape_fly` latch so long sublight shade
/// legs stay committed while closing distance instead of expiring at 15 s and oscillating between
/// clustered shades, and stall out cleanly after 30 s with no closing progress.
#[derive(Debug, Clone, Copy)]
pub struct EscapeFlyProgress {
    pub started_ms: u64,
    pub best_dist_m: f64,
    pub best_dist_ms: u64,
    pub last_dist_m: f64,
    pub growing_ticks: u8,
    pub is_away: bool,
}

/// Non-blocking P0 Safety Shield mode machine (re-evaluated every tick against live `WorldState`).
#[derive(Debug, Default, Clone)]
pub struct EscapeMode {
    pub active: bool,
    pub recoverable: bool,
    pub last_contact: Option<String>,
    pub salve_used_ms: u64,
    /// Backoff timestamp after an `EscapeCast` failure (e.g. cast cooldown or >800 K heat) so the
    /// next tick falls back immediately to a Leap escape instead of stalling.
    pub cast_backoff_until_ms: u64,
    /// Until when its cast does not wait for a Leap to make room, because the last one did not start.
    pub leap_backoff_until_ms: u64,
    /// Consecutive escape Leap activation refusals without engaging.
    pub leap_refusal_streak: u32,
    /// True after a permanent Leap refusal (e.g. `LeapNeedsBooster`) until a usable Leap is fitted.
    pub leap_permanently_refused: bool,
    /// True while the ship is physically inside an enclosing structure (such as a Creche) so
    /// escapes never fire a multi-km Leap into interior walls.
    pub indoors: bool,
    /// Until when a pure non-combat shade escape stays sublight instead of retrying a Leap that
    /// hit an obstacle (`leap_ends_elsewhere`).
    pub shade_leap_backoff_until_ms: u64,
    /// Origin and target of the last blocked shade Leap so the backoff only holds for that line
    /// and place.
    pub shade_leap_blocked_line: Option<(Vec3, Vec3)>,
    /// Whether the ship Leaps on, because a player could have it in reach before a cast has taken it away.
    pub leaps_on: bool,
    /// Whether a player has attacked the ship. They can come after it when they have let go of it, so this escape goes on
    /// until its cast.
    pub from_a_player: bool,
    /// Specific player `ball_id`s that caused `from_a_player` (aggressors, stronger ships, or break-off target).
    /// When non-empty, `is_hunted` only keeps escaping while one of those threats (or a new attacker / stronger
    /// ship) is still in view, so a harmless or shielded bystander appearing later cannot prolong the escape.
    pub fleeing_balls: HashSet<String>,
    /// Whether fight-back has stopped counting on its aimed gun until the escape ends: the gun was unpowered or
    /// out of slugs, or the capacitor short of a shot and a Leap away.
    pub gun_out: bool,
    /// Debounces redundant `fly_to` calls to the same escape point while the ship is already
    /// accelerating away so EVE Frontier guidance does not reset thrust to 4-11 m/s.
    pub last_escape_fly: Option<(Vec3, u64)>,
    /// Closing-distance progress for `last_escape_fly`.
    pub escape_fly_progress: Option<EscapeFlyProgress>,
    /// Whether the last `P0:safety` `FlyToPoint` order was accepted by the game.
    pub escape_fly_accepted: bool,
    /// Last error recorded when a `P0:safety` escape order failed or was refused.
    pub last_escape_error: Option<String>,
    /// How much of a planned way to the shade is left to fly. Such a way can lead away from the shade at first.
    pub route_left_m: Option<f64>,
    /// One-shot shade destination that made < 50 m closing progress over 30 s while sunlit so the
    /// session blacklists it in `options.no_shade` and tries the next candidate.
    pub stalled_shade_point: Option<Vec3>,
    /// Whether this escape is, or was at any time, from players who did nothing.
    pub stepped_aside: bool,
    /// Whether it is, or was, from anyone, and not from heat or Strain alone.
    pub from_someone: bool,
    /// Whether it is, or was, from raiders while no player threatened the ship.
    pub from_raiders: bool,
    /// Where the mission has such an escape cast first. It is asked at every look, and what it last named holds until the
    /// escape ends, since its rule may no longer match once a Leap has taken the ship away from them.
    pub mission_names: Option<EscapePlace>,
    /// Whether the mission goes on after such an escape, by its last word on that, if it has said so at all.
    pub mission_goes_on: Option<bool>,
    /// How its harvest comes back then, likewise.
    pub mission_comes_back: ComeBack,
    /// The solar system and the place where the ship was when the escape began.
    pub began_at: Option<(u64, Vec3)>,
    /// The place that the mission has named, while the escape is from raiders only.
    pub goes_to: Option<EscapePlace>,
    /// Whether it is, or was, from anything but heat, also from players whom only the mission's step does not allow.
    pub from_more_than_heat: bool,
    /// Whether the last Leap of the escape is not over yet. The ship may still coast.
    pub is_leaping: bool,
    /// The speed limit that the engines give the ship: the lowest one seen so far. A Leap raises it.
    pub engine_limit_mps: Option<f64>,
    /// The ship ball ID for which `engine_limit_mps` was learned, so a change of hull starts anew.
    pub engine_limit_ship: Option<String>,
    /// Whether it still turns the ship onto its line or drives it.
    pub is_driven: bool,
    /// Whether a Leap has taken the ship away since it was last attacked.
    pub has_fled: bool,
    /// Whether it did, and to where the ship is safe but for the damage it has taken, with no shade to go to.
    pub rests_here: bool,
    /// Whether a goal waits for the end of the escape to fly on from wherever the ship is then.
    pub goal_flies_on: bool,
    /// The known shade in which the mission's present flight ends, if it ends in one.
    pub goal_shade: Option<Vec3>,
    /// Set when an `off_target` cast or failed order left the ship in overheating sunlight so it
    /// seeks shade or casts away immediately instead of waiting to overheat.
    pub leave_sunlight: bool,
    /// Set when `leave_sunlight` came from an `off_target` cast landing into overheating sunlight;
    /// stays latched across active missions and raised shields until shade/cold space is reached.
    pub off_target_sunlight: bool,
    /// Set when this escape involved overheating or hot sunlight, so shade cooldown waits until
    /// the hull is below overheat and the Shell's heat effect has cleared before resuming.
    pub from_heat: bool,
    /// Previous `(heat_grace, now_ms)` sample while cooling below overheat in shade with
    /// `heat_triggered == false`, so a frozen/static grace reading cannot hold cooldown forever.
    pub grace_sample: Option<(f64, u64)>,
    /// True when this active escape/engagement entered combat via a mission policy's
    /// `PolicyDecision::Fight`, so residual hull damage once the attacker leaves resolves
    /// cleanly as recoverable instead of escalating to a mission-dropping `Hit` escape.
    pub from_policy_fight: bool,
    /// True on ticks where a heat-only escape above the 800 K cast limit has no shade or motion
    /// escape available and can only wrap Thermal Salves, so helpful steps (Thermal Salve craft,
    /// jettison, short flights) are not blocked.
    pub salves_only: bool,
}

/// The goal id of an escape's order to give the ship its power back.
pub(crate) const ESCAPE_POWER: &str = "P0:power";
/// How far the ship must move before a blocked shade Leap backoff is lifted.
pub(crate) const SHADE_LEAP_BACKOFF_MOVE_M: f64 = 20_000.0;
/// How far another shade target must lie before a blocked shade Leap backoff is lifted.
pub(crate) const SHADE_LEAP_BACKOFF_TARGET_M: f64 = 50_000.0;

impl EscapeMode {
    /// Records an `EscapeCast` failure so subsequent ticks fall back to Leap escape for 15 s.
    pub fn note_cast_failed(&mut self, now_ms: u64) {
        self.cast_backoff_until_ms = now_ms.saturating_add(15_000);
        self.from_a_player = false;
        self.leave_sunlight = false;
        self.fleeing_balls.clear();
    }

    /// Records that its Leap did not start, backing off Leap activation so repeated refusals do
    /// not hold the ship in a tight retry loop.
    pub(crate) fn note_leap_refused(&mut self, now_ms: u64) {
        self.leap_refusal_streak = self.leap_refusal_streak.saturating_add(1);
        let backoff_ms = if self.leap_refusal_streak >= 3 { 60_000 } else { 15_000 };
        self.leap_backoff_until_ms = now_ms.saturating_add(backoff_ms);
    }

    pub(crate) fn is_leap_backed_off(&self, now_ms: u64) -> bool {
        self.leap_permanently_refused || now_ms < self.leap_backoff_until_ms
    }

    /// Records a permanent Leap activation refusal (such as `LeapNeedsBooster`) that will not pass
    /// on its own until module fitment changes.
    pub(crate) fn note_leap_unavailable(&mut self, now_ms: u64) {
        self.leap_refusal_streak = self.leap_refusal_streak.saturating_add(1);
        self.leap_permanently_refused = true;
        self.leap_backoff_until_ms = now_ms.saturating_add(300_000);
        self.clear_escape_fly();
    }

    /// Clears Leap refusal tracking once a Leap engages cleanly or fitment restores a usable Leap.
    pub(crate) fn note_leap_usable(&mut self) {
        self.leap_refusal_streak = 0;
        self.leap_permanently_refused = false;
        self.leap_backoff_until_ms = 0;
    }

    /// Records that a shade escape Leap ended early because an obstacle stood in its path,
    /// together with its `(from, to)` line when known, so for 60 s pure non-combat shade escapes
    /// steer around the obstacle at sublight on that line and place instead of repeatedly firing
    /// blocked Leaps.
    pub(crate) fn note_shade_leap_blocked_at(&mut self, now_ms: u64, line: Option<(Vec3, Vec3)>) {
        self.shade_leap_backoff_until_ms = now_ms.saturating_add(60_000);
        self.shade_leap_blocked_line = line;
    }

    /// True when a shade Leap was blocked at the current place within the backoff window.
    pub(crate) fn shade_leap_blocked_here(&self, now_ms: u64, here: Vec3) -> bool {
        if now_ms >= self.shade_leap_backoff_until_ms {
            return false;
        }
        match self.shade_leap_blocked_line {
            Some((blocked_from, _)) => norm(sub(here, blocked_from)) < SHADE_LEAP_BACKOFF_MOVE_M,
            None => true,
        }
    }

    /// True when the shade Leap backoff still bars retrying this line from `here` to `target`.
    /// Lifts the bar once the ship has moved on or aims at another shade, and ignores it when a
    /// sublight flight takes longer than the time left before Shell heat injury.
    pub(crate) fn shade_leap_backoff_active(
        &mut self,
        world: &ArbiterWorld,
        here: Vec3,
        target: Vec3,
    ) -> bool {
        if world.now_ms >= self.shade_leap_backoff_until_ms {
            return false;
        }
        if let Some((blocked_from, blocked_to)) = self.shade_leap_blocked_line
            && (norm(sub(here, blocked_from)) >= SHADE_LEAP_BACKOFF_MOVE_M
                || norm(sub(target, blocked_to)) >= SHADE_LEAP_BACKOFF_TARGET_M)
        {
            self.shade_leap_backoff_until_ms = 0;
            self.shade_leap_blocked_line = None;
            return false;
        }
        let dist_m = norm(sub(target, world.ws.rests()));
        let sublight_s = dist_m / world.ws.ship_params.cruise_speed_mps.max(25.0);
        let cal = ghost_world::safety_filter::SafetyCalibration::default();
        let injury_s = ghost_world::thermal::forecast_heat_loss(
            world.snap.internal_k,
            world.snap.external_k,
            world.snap.overheat_at_k,
            world.ws.heat_grace,
            world.ws.heat_triggered,
            world.ws.salve_immune_s,
            world.ws.shell_points,
            world.ws.shell_points_cap,
            world.ws.tau_heat_s,
            world.ws.effective_sublight_offset_k(&cal),
            0.0,
            0.0,
            world.has_cast_gear,
            &cal,
        )
        .map(|f| f.injury_s);
        let about_to_overheat = world.ws.heat_triggered || world.ws.heat_grace >= 0.5;
        if about_to_overheat && injury_s.is_some_and(|t| sublight_s > t) {
            return false;
        }
        true
    }

    /// Whether the ship has to get away, or has not yet got away from a player who attacked it.
    pub(crate) fn is_needed(&self, world: &ArbiterWorld, base_hull: f64, limits: &SafetyLimits) -> bool {
        if self.is_hunted(world) || escape_needed(world, base_hull, limits) {
            return true;
        }
        // When an off_target cast or failed order left the ship in overheating sunlight (>= overheat_at_k),
        // leave immediately instead of waiting for internal temperature to climb toward overheat_at_k.
        self.leave_sunlight
            && world.snap.in_space
            && !world.ws.docked
            && !world.snap.cannot_move()
            && !self.rests_here
            && !world.snap.is_shaded(limits.sunlit_k)
            && world.snap.external_k >= world.snap.overheat_at_k
            && (should_cast_for_escape(&world.ws, None, world.has_cast_gear, false)
                || (world.snap.all_players.is_empty() && leads_to_shade(&world.chain_state)))
    }

    /// Whether a player who threatened the ship could still come after it, and a cast would end that.
    /// Non-attacking ships with a freshly raised Displacement Shield cannot chase or fire, and unrelated
    /// non-stronger bystanders do not prolong an escape once the original threat is gone.
    fn is_hunted(&self, world: &ArbiterWorld) -> bool {
        if !self.from_a_player || !world.can_cast_away() {
            return false;
        }
        world.snap.all_players.iter().any(|ship| {
            !ship.is_shielded_non_aggressor()
                && (self.fleeing_balls.is_empty()
                    || self.fleeing_balls.contains(&ship.ball_id)
                    || ship.attacking_me
                    || ship.targeting_me
                    || world.snap.stronger.iter().any(|s| s.ball_id == ship.ball_id))
        })
    }

    /// Whether the ship has only raiders to get away from, in view or left behind by this escape. Players in view who do
    /// not threaten it do not matter.
    pub(crate) fn leaves_only_raiders(&self, world: &ArbiterWorld) -> bool {
        let is_from_raiders = self.active && self.from_raiders || !world.snap.npcs.is_empty();
        let was_threatened = self.active && !self.fleeing_balls.is_empty() || world.snap.hit_by_another;
        is_from_raiders && (world.snap.all_players.is_empty() || !was_threatened && world.no_player_threatens())
    }

    /// Whether the mission has said of the escape under way where it goes or what comes after it.
    pub(crate) fn mission_has_said(&self) -> bool {
        self.active && (self.mission_names.is_some() || self.mission_goes_on.is_some())
    }

    /// Learns the engines' speed limit from a ship that no Leap can be driving.
    /// Resets when `ship_ball_id` changes so a faster hull's engines are not mistaken for a Leap.
    pub(crate) fn note_engine_limit(
        &mut self,
        ship_ball_id: Option<&str>,
        speed_mps: f64,
        limit_mps: Option<f64>,
    ) {
        if let Some(id) = ship_ball_id
            && self.engine_limit_ship.as_deref() != Some(id)
        {
            self.engine_limit_mps = None;
            self.engine_limit_ship = Some(id.to_owned());
        }
        if let Some(mps) = limit_mps.filter(|&mps| mps > 0.0 && (mps <= LEAPING_MPS || speed_mps < AT_REST_MPS)) {
            self.engine_limit_mps = Some(self.engine_limit_mps.map_or(mps, |lowest| lowest.min(mps)));
        }
    }

    /// Clears the active escape flight latch and its progress tracker.
    pub(crate) fn clear_escape_fly(&mut self) {
        self.last_escape_fly = None;
        self.escape_fly_progress = None;
        self.escape_fly_accepted = false;
    }

    /// Whether the latched escape flight was accepted by the game and the ship is getting nearer
    /// to its target (or actively leaping / already within 150 m).
    pub(crate) fn escape_fly_closing(&self, world: &ArbiterWorld) -> bool {
        let Some((latched_pt, _)) = self.last_escape_fly else {
            return false;
        };
        if !self.escape_fly_accepted {
            return false;
        }
        let Some(here) = world.snap.position else {
            return false;
        };
        let to_target = sub(latched_pt, here);
        let dist_now = norm(to_target);
        if dist_now <= 150.0 {
            return true;
        }
        if world.ws.leaping {
            return norm(world.ws.vel) < 1.0 || dot(world.ws.vel, to_target) > 0.0;
        }
        if dot(world.ws.vel, to_target) > 0.0 {
            return true;
        }
        if let Some(prog) = self.escape_fly_progress {
            let current_dist = self.route_left_m.unwrap_or(dist_now);
            if current_dist < prog.best_dist_m {
                return true;
            }
        }
        false
    }

    /// Counts progress from here on along a planned way of this length.
    pub(crate) fn follow_route(&mut self, left_m: f64, now_ms: u64) {
        self.route_left_m = Some(left_m);
        self.escape_fly_progress = Some(EscapeFlyProgress {
            started_ms: now_ms,
            best_dist_m: left_m,
            best_dist_ms: now_ms,
            last_dist_m: left_m,
            growing_ticks: 0,
            is_away: false,
        });
    }

    /// Consumes a shade point that stalled without closing progress so the session blacklists it.
    pub(crate) fn take_stalled_shade_point(&mut self) -> Option<Vec3> {
        self.stalled_shade_point.take()
    }

    /// Lets the next look give its orders again, because the last ones were not carried out.
    pub(crate) fn forget_orders(&mut self) {
        self.clear_escape_fly();
        self.last_escape_error = None;
        self.salve_used_ms = 0;
    }
}

/// Whether the safety chain, an attack or the heat calls for an escape. In a sun that the ship knows no shade from, its
/// missions keep it until it gets hot, and also then when an escape could do nothing about it: one of them may lead to a
/// dock, or to shade farther away.
pub(crate) fn escape_needed(world: &ArbiterWorld, base_hull: f64, limits: &SafetyLimits) -> bool {
    if !world.snap.aggressors.is_empty()
        || world.snap.hull_damage > base_hull + 0.5
        || world.feral_must_escape
    {
        return true;
    }
    let is_hot = is_hot(&world.snap, limits);
    let cal = SafetyCalibration::default();
    let planned_flight_safe = world.ws.planned_flight.as_ref().is_some_and(|p| {
        let live = p.live_remaining(&world.ws, &cal);
        if world.snap.speed >= AT_REST_MPS {
            p.within_budget(&world.ws, &live)
        } else {
            !world.snap.cannot_move()
                && p.goal_in_shade
                && p.peak_grace <= ghost_world::thermal::SAFE_PEAK_GRACE
                && live.within_grace_budget
        }
    });
    match &world.chain_state {
        ChainState::Open { contact: SafetyContact::Cover, plan: None, .. } => {
            let can_cast = should_cast_for_escape(&world.ws, None, world.has_cast_gear, false);
            is_hot && (can_cast || world.ws.thermal_salves > 0 || world.nearest_shade_point().is_some())
        }
        ChainState::Open { .. } => true,
        ChainState::Closed { .. } => is_hot && !planned_flight_safe,
    }
}

/// Whether the ship is actively overheating or building Shell heat grace in sunlight without
/// active Thermal Salve immunity (with no fixed sub-overheat margin).
fn is_hot(snap: &SafetySnapshot, limits: &SafetyLimits) -> bool {
    snap.is_sunlit_overheating(limits)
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
pub(crate) fn is_safe_but_hurt(ws: &WorldState, envelope: &RiskEnvelope, cal: &SafetyCalibration) -> bool {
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
        contact_label: String,
    },
}

/// Per-tick override produced by a mission's `on_stranger` and/or `on_escape` Python functions.
#[derive(Debug, Clone, Default)]
pub struct PolicyTickOverride {
    /// True when `on_escape` explicitly chose `stay`: suppresses all built-in escapes (including
    /// heat/sunlight and combat) and clears any active escape without dropping foreground goals.
    pub suppress_all_escape: bool,
    /// True when `on_stranger` explicitly chose `stay` (without `on_escape` suppressing all):
    /// suppresses stranger/combat escapes while keeping non-stranger thermal escapes active.
    pub suppress_stranger_escape: bool,
    /// When `Some((reason, drops_mission))`, forces an escape immediately even when built-in
    /// `escape_needed` is false.
    pub force_escape: Option<(String, bool)>,
    /// True when `on_stranger` or `on_escape` explicitly chose `fight`: forces fight-back
    /// posture (and suppresses flee) against the active attacker or nearest non-friend stranger.
    pub force_fight: bool,
    /// Where `on_escape` has an escape from raiders cast first.
    pub to: Option<EscapePlace>,
    /// Whether `on_escape` has the mission go on after an escape from raiders, when it says so.
    pub go_on: Option<bool>,
    /// What it says of how a harvest comes back then.
    pub come_back: ComeBack,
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
        self.tick_with_policy(world, base_hull, options, &PolicyTickOverride::default())
    }

    /// Like [`EscapeMode::tick`], applying an optional mission-supplied [`PolicyTickOverride`].
    pub fn tick_with_policy(
        &mut self,
        world: &ArbiterWorld,
        base_hull: f64,
        options: &RunOptions,
        policy: &PolicyTickOverride,
    ) -> EscapeTick {
        if policy.suppress_all_escape {
            self.active = false;
            self.recoverable = false;
            self.clear_escape_fly();
            self.last_escape_error = None;
            self.from_heat = false;
            self.from_someone = false;
            self.from_a_player = false;
            self.from_policy_fight = false;
            self.stepped_aside = false;
            self.leave_sunlight = false;
            self.off_target_sunlight = false;
            self.salves_only = false;
            self.grace_sample = None;
            self.stalled_shade_point = None;
            self.fleeing_balls.clear();
            return EscapeTick::Nominal;
        }
        if policy.suppress_stranger_escape && !policy.force_fight && policy.force_escape.is_none() {
            let non_stranger_hot = is_hot(&world.snap, &options.limits)
                || self.leave_sunlight
                || matches!(
                    world.chain_state,
                    ChainState::Open {
                        contact: SafetyContact::Heat | SafetyContact::StrainAndCorruption,
                        ..
                    }
                );
            let non_stranger_raiders = world.feral_must_escape
                || (world.ws.threats.npc_fire_only && !world.snap.aggressors.is_empty());
            if !non_stranger_hot && !non_stranger_raiders {
                self.active = false;
                self.clear_escape_fly();
                self.last_escape_error = None;
                self.from_someone = false;
                self.from_a_player = false;
                self.from_policy_fight = false;
                self.stepped_aside = false;
                self.fleeing_balls.clear();
                return EscapeTick::Nominal;
            }
        }
        self.salves_only = false;
        let leapt_on = std::mem::take(&mut self.leaps_on);
        let is_hunted = !policy.suppress_stranger_escape && self.is_hunted(world);
        let forced_escape = policy.force_escape.as_ref();
        if policy.force_fight {
            self.from_policy_fight = true;
        }
        let post_policy_fight_residual = self.from_policy_fight
            && !policy.force_fight
            && forced_escape.is_none()
            && world.snap.aggressors.is_empty()
            && !world.ws.threats.under_active_fire
            && !world.ws.threats.targeting_me
            && world
                .snap
                .all_players
                .iter()
                .all(|s| s.friend || s.tribe_member || s.empty_hull || s.npc);
        let non_combat_hot = is_hot(&world.snap, &options.limits)
            || self.leave_sunlight
            || world.feral_must_escape
            || matches!(
                world.chain_state,
                ChainState::Open {
                    contact: SafetyContact::Heat | SafetyContact::StrainAndCorruption,
                    ..
                }
            );
        let is_needed = if post_policy_fight_residual && !non_combat_hot {
            false
        } else {
            forced_escape.is_some()
                || policy.force_fight
                || self.is_needed(world, base_hull, &options.limits)
        };
        // Getting away from players who did nothing needs no shade when a goal flies on.
        let ends_anywhere = self.stepped_aside && self.recoverable && self.goal_flies_on;
        // A ship at rest in shade has got there, and cools down where it is.
        let rests_in_shade =
            world.snap.is_shaded(options.limits.sunlit_k) && world.snap.speed < AT_REST_MPS && !world.ws.leaping;
        let goes_on = self.active && !ends_anywhere && !rests_in_shade && !world.is_held_still();
        if is_needed || (goes_on && leads_to_shade(&world.chain_state)) {
            let forced_player_escape = forced_escape.is_some_and(|(_, drops)| *drops);
            let has_aggressors =
                is_hunted || !world.snap.aggressors.is_empty() || forced_player_escape;
            let is_attacked = has_aggressors
                || world.ws.threats.under_active_fire
                || world.ws.threats.targeting_me
                || world.snap.hull_damage > base_hull + 0.5;
            let (contact_label, reason, plan, drops_mission) = if let Some((why, drops)) = forced_escape {
                let plan = match &world.chain_state {
                    ChainState::Open { plan, .. } => plan.clone(),
                    ChainState::Closed { best_backup, .. } => Some(best_backup.clone()),
                };
                ("MissionPolicy".into(), why.clone(), plan, *drops)
            } else {
                match &world.chain_state {
                    ChainState::Open {
                        contact,
                        plan,
                        reason,
                    } => (
                        format!("{contact:?}"),
                        reason.clone(),
                        plan.clone(),
                        contact.drops_mission() && !policy.force_fight,
                    ),
                    ChainState::Closed { best_backup, .. } if is_needed => (
                        if policy.force_fight { "MissionPolicy".into() } else { "Inflight".into() },
                        match is_attacked {
                            true => "it has been attacked".into(),
                            false if policy.force_fight => "mission policy chose fight".into(),
                            false => format!("it is {:.0} K hot inside, in the sun", world.snap.internal_k),
                        },
                        Some(best_backup.clone()),
                        is_attacked && !policy.force_fight,
                    ),
                    ChainState::Closed { best_backup, .. } => (
                        self.last_contact.clone().unwrap_or_default(),
                        "safe but for the sun".into(),
                        Some(best_backup.clone()),
                        false,
                    ),
                }
            };
            // Players who do nothing only interrupt a goal, unless one of them would win a fight. A ship that cannot move
            // never leaves its place, so nothing displaces its missions either.
            let raiders_only = world.ws.threats.npc_fire_only;
            let is_weaker = !world.snap.stronger.is_empty();
            let steps_aside = world.ws.threats.leap_first && !raiders_only && !is_attacked && !is_weaker;
            self.stepped_aside |= steps_aside;
            self.from_someone |= steps_aside || is_attacked || is_weaker;
            self.from_someone |= raiders_only && world.ws.threats.known_hostile_evade;
            // (an escape that only begins now has nothing from the one before)
            self.from_more_than_heat = (self.active && self.from_more_than_heat)
                || self.from_someone
                || world.ws.threats.known_hostile_evade
                || world.ws.strain_active()
                || world.ws.corruption_active()
                || matches!(
                    world.chain_state,
                    ChainState::Open {
                        contact: SafetyContact::Hit | SafetyContact::Company | SafetyContact::StrainAndCorruption,
                        ..
                    }
                );
            self.from_heat |= is_hot(&world.snap, &options.limits)
                || self.leave_sunlight
                || matches!(
                    world.chain_state,
                    ChainState::Open {
                        contact: SafetyContact::Heat,
                        ..
                    }
                );
            self.grace_sample = None;
            // (once the ship is away from them, no look tells of raiders any more)
            let leaves_raiders = (!forced_player_escape || world.snap.all_players.is_empty())
                && self.leaves_only_raiders(world);
            // The mission's own rule can have the ship leave raiders before any of them attacks.
            self.from_raiders = (self.active && self.from_raiders)
                || raiders_only
                || (forced_escape.is_some() && leaves_raiders);
            let only_from_raiders = self.from_raiders && (raiders_only || leaves_raiders);
            if !self.active {
                (self.mission_names, self.mission_goes_on) = (None, None);
                self.mission_comes_back = ComeBack::default();
                self.began_at = world.snap.position.map(|here| (world.snap.solar_system_id, here));
            }
            self.mission_names = policy.to.or(self.mission_names);
            self.mission_goes_on = policy.go_on.or(self.mission_goes_on);
            self.mission_comes_back = policy.come_back.or(self.mission_comes_back);
            self.goes_to = self.mission_names.filter(|_| only_from_raiders);
            // The mission's word on that goes before whether such an escape would end it.
            let drops_mission = match self.mission_goes_on.filter(|_| only_from_raiders) {
                Some(goes_on) => !goes_on,
                None => drops_mission,
            };
            let is_recov = options.auto_resume && (!drops_mission || steps_aside || world.is_held_still());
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
            // A flight order waits until the game has answered one to refuel the ship or to serve a machine, which can take
            // seconds. A ship that cannot move has nothing better to do.
            if !world.is_held_still() {
                blocked.insert(ResourceSlot::ShipSystem);
                blocked.extend(world.industry.values().map(IndustrySlot::resource));
            }

            if !options.auto_escape {
                return EscapeTick::Active {
                    proposals: vec![CommandProposal {
                        priority: 0,
                        goal_id: "P0:safety".into(),
                        resource: ResourceSlot::HullMotion,
                        command: ShipCommand::Stop,
                        reason: format!("stop-only safety abort: {reason}"),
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
                    goal_id: ESCAPE_POWER.into(),
                    resource: ResourceSlot::ShipSystem,
                    command: ShipCommand::SetShipPower { powered: true },
                    reason: "restore ship power before escape".into(),
                });
            }

            let backup: Option<BackupPlan> = plan.or_else(|| evaluate_backup_decision(&world.ws).1);
            let strain_contact = matches!(
                world.chain_state,
                ChainState::Open {
                    contact: SafetyContact::StrainAndCorruption,
                    ..
                }
            );
            let thermal_safe_for_duel = policy.force_fight
                || (world.ws.internal_k < world.snap.overheat_at_k - 60.0 && !strain_contact);
            let fights_back = policy.force_fight || options.when_attacked() != WhenAttacked::Leave;
            let has_never = options.overlay.has_any_never_attack();
            let blocked_target = |ball_id: &str| {
                let mut ships = world.snap.all_players.iter().chain(&world.snap.aggressors);
                match ships.find(|ship| ship.ball_id == ball_id) {
                    Some(ship) if ship.empty_hull || ship.tribe_member => true,
                    Some(ship) => match ship.pilot_id {
                        Some(id) => options.overlay.is_never_attack(id),
                        None => has_never,
                    },
                    None => has_never,
                }
            };
            let forced_duel_assessment: Option<DuelAssessment> = if policy.force_fight {
                let candidate = world
                    .snap
                    .aggressors
                    .iter()
                    .find(|s| !s.npc && !s.empty_hull && !s.tribe_member && !blocked_target(&s.ball_id))
                    .or_else(|| {
                        world
                            .snap
                            .all_players
                            .iter()
                            .filter(|s| !s.npc && !s.friend && !s.empty_hull && !s.tribe_member && !blocked_target(&s.ball_id))
                            .min_by(|a, b| a.distance_m.total_cmp(&b.distance_m))
                    });
                candidate.map(|target| {
                    let hull_frac = if world.snap.hull_hp > 0.0 {
                        ((world.snap.hull_hp - world.snap.hull_damage) / world.snap.hull_hp).clamp(0.0, 1.0)
                    } else {
                        1.0
                    };
                    evaluate_duel_gate(
                        None,
                        WhenAttacked::Fight,
                        world.now_ms,
                        Some(&target.name),
                        Some(target.ball_id.clone()),
                        &[],
                        target.distance_m,
                        hull_frac,
                    )
                })
            } else {
                None
            };
            let certified_duel = if fights_back && thermal_safe_for_duel {
                world
                    .active_duel_assessment
                    .as_ref()
                    .and_then(|duel| {
                        let weapon_id = world.fitted_weapon_id.as_ref()?;
                        let target_ball_id = duel.attacker_ball_id.as_ref()?;
                        if (duel.gate_pass || policy.force_fight)
                            && world.fitted_weapon_range_m > 0.0
                            && !blocked_target(target_ball_id)
                        {
                            Some((duel, target_ball_id.clone(), weapon_id.clone()))
                        } else {
                            None
                        }
                    })
                    .or_else(|| {
                        let duel = forced_duel_assessment.as_ref()?;
                        let weapon_id = world.fitted_weapon_id.as_ref()?;
                        let target_ball_id = duel.attacker_ball_id.as_ref()?;
                        if world.fitted_weapon_range_m > 0.0 && !blocked_target(target_ball_id) {
                            Some((duel, target_ball_id.clone(), weapon_id.clone()))
                        } else {
                            None
                        }
                    })
            } else {
                None
            };
            if policy.force_fight && certified_duel.is_none() && forced_escape.is_none() {
                // Mission policy explicitly chose to stand and fight, and either no weapon is fitted
                // or the mission itself handles combat: never overrule by fleeing.
                self.active = false;
                self.clear_escape_fly();
                self.last_escape_error = None;
                return EscapeTick::Nominal;
            }
            // A shot of an aimed gun takes 30 MJ, which has to leave enough for the Leap that gets the ship away. Once
            // the gun cannot fire, the ship gets away for good.
            let aimed = world.fitted_weapon_aimed;
            if aimed && certified_duel.is_some() && world.ws.cap_mj < SHOT_MIN_CAP_MJ {
                self.gun_out = true;
            }
            let certified_duel = certified_duel.filter(|_| !(aimed && self.gun_out));
            let no_player_threat = raiders_only || world.no_player_threatens();
            let thermal_safe_for_ferals = world.snap.overheat_at_k <= 0.0
                || world.ws.internal_k
                    < world.snap.overheat_at_k - crate::raid::AUTO_FIGHT_OVERHEAT_MARGIN_K;
            let feral_fight = if certified_duel.is_none()
                && !strain_contact
                && no_player_threat
                && thermal_safe_for_ferals
            {
                world
                    .active_feral_fight
                    .as_ref()
                    .filter(|f| f.fight)
                    .and_then(|feral| {
                        let target_ball_id = feral.target_ball_id.as_ref()?;
                        Some((feral, target_ball_id.clone(), world.fitted_weapon_id.clone()))
                    })
            } else {
                None
            };
            let stand_and_fight = certified_duel.is_some() || feral_fight.is_some();
            // The ship that stands and fights may go on where it is once the other has let go of it.
            let newly_from_player = is_attacked && !raiders_only && !stand_and_fight;
            self.from_a_player |= newly_from_player;
            if self.from_a_player {
                for agg in world.snap.aggressors.iter().filter(|a| !a.npc && !a.ball_id.is_empty()) {
                    self.fleeing_balls.insert(agg.ball_id.clone());
                }
                for strong in &world.snap.stronger {
                    if !strong.ball_id.is_empty() {
                        self.fleeing_balls.insert(strong.ball_id.clone());
                    }
                }
                if let Some(danger) = world.snap.danger.as_ref().filter(|d| d.must_leave()) {
                    for attacker in danger.to_leave() {
                        if !attacker.ball_id.is_empty() {
                            self.fleeing_balls.insert(attacker.ball_id.clone());
                        }
                    }
                }
                if let Some(left) = options.limits.breaks_off_from.as_ref().filter(|id| !id.is_empty()) {
                    self.fleeing_balls.insert(left.clone());
                }
            }
            let stays_in_shade =
                !is_hunted && forced_escape.is_none() && stays_in_shade(&world.chain_state, &world.snap, &options.limits);
            // From its order until it takes the ship away, a cast holds it nearly still. So the ship Leaps on for as long
            // as a player could have it in reach by then, unless the sun would hurt it meanwhile.
            self.leaps_on = !stand_and_fight
                && !(steps_aside || stays_in_shade || is_hot(&world.snap, &options.limits))
                && world.now_ms >= self.leap_backoff_until_ms
                && world.can_cast_away()
                && leaps_from_a_player(&world.ws, has_aggressors)
                && world.is_reached_before_a_cast(&options.limits);
            if self.leaps_on && !leapt_on {
                self.clear_escape_fly();
            }
            // The estimate for raiders counts on the whole Leap. The cast can charge as soon as the ship only coasts.
            let want_cast = !stand_and_fight
                && !self.leaps_on
                && !(raiders_only && self.is_driven)
                && world.now_ms >= self.cast_backoff_until_ms
                && should_cast_for_escape(&world.ws, backup.as_ref(), world.has_cast_gear, has_aggressors);

            // 2. Abort conflicting cast plot before escape maneuvers.
            if world.ws.cast_plotted && !want_cast {
                proposals.push(CommandProposal {
                    priority: 0,
                    goal_id: "P0:safety".into(),
                    resource: ResourceSlot::CastSlot,
                    command: ShipCommand::CastAbort,
                    reason: "abort conflicting cast plot".into(),
                });
            }

            // 3. Wrap a thermal salve when requested (20 s cooldown), or when hot in sunlight
            // with no backup plan (no shade in reach and no cast gear) so missions do not cook.
            let wants_salve = backup.as_ref().is_some_and(|b| b.use_thermal_salve)
                || (backup.is_none() && is_hot(&world.snap, &options.limits));
            let salve_ready = self.salve_used_ms == 0
                || world.now_ms.saturating_sub(self.salve_used_ms) >= 20_000;
            if wants_salve
                && !world.ws.heat_immune
                && world.ws.thermal_salves > 0
                && salve_ready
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
                });
            }

            // 4. Emit the fight-back (as the overlay's `when_attacked` says, against an attacker) or escape actuator
            // command. If the ship is still docked or in docking mode, clear docking first without latching
            // a fly target or issuing a cast that the game would refuse with `docked`.
            let opens_range = self.leaps_on || close_armed_attacker_needs_leap_first(&world.ws, has_aggressors);
            let needs_motion_for_escape = if let Some((duel, _, _)) = &certified_duel {
                let fight_min_m = duel.recommended_fight_min_m.max(LASER_KILL_RANGE_M);
                fight_moves(world).is_some()
                    || duel.action == DuelAction::OpenRange
                    || duel.range_m < fight_min_m
            } else if feral_fight.is_some() {
                false
            } else if want_cast {
                true
            } else if (self.rests_here && !self.leaps_on && !is_hot(&world.snap, &options.limits))
                || stays_in_shade
            {
                false
            } else {
                opens_range
                    || self.leaps_on
                    || forced_player_escape
                    || matches!(
                        backup.as_ref().map(|b| &b.primitive),
                        Some(BackupPrimitive::Shade { .. } | BackupPrimitive::AwayThenShade { .. })
                    )
                    || world.nearest_shade_point().is_some()
            };
            if world.ws.docked && needs_motion_for_escape {
                self.clear_escape_fly();
                proposals.push(CommandProposal {
                    priority: 0,
                    goal_id: "P0:safety".into(),
                    resource: ResourceSlot::HullMotion,
                    command: ShipCommand::Undock,
                    reason: format!("undock before safety escape ({contact_label})"),
                });
            } else if world.ws.docking_mode {
                self.clear_escape_fly();
                proposals.push(CommandProposal {
                    priority: 0,
                    goal_id: "P0:safety".into(),
                    resource: ResourceSlot::HullMotion,
                    command: ShipCommand::CancelDocking,
                    reason: "cancel docking during safety escape".into(),
                });
            } else if let Some((duel, target_ball_id, weapon_id)) = certified_duel {
                let fight_min_m = duel.recommended_fight_min_m.max(LASER_KILL_RANGE_M);
                let in_weapon_range = duel.range_m <= world.fitted_weapon_range_m
                    && duel
                        .recommended_fight_max_m
                        .is_none_or(|mx| duel.range_m <= mx);
                if fight_moves(world).is_some() {
                    // The pilot's strategy moves the ship between the ticks, and each tick fires the guns that can.
                    self.clear_escape_fly();
                    proposals.push(CommandProposal {
                        priority: 0,
                        goal_id: "P0:safety".into(),
                        resource: ResourceSlot::MinerOrWeapon,
                        command: ShipCommand::EngageTarget {
                            target_ball_id,
                            weapon_module_id: weapon_id,
                        },
                        reason: format!(
                            "duel by strategy {} against {} (range={:.0} m): {}",
                            duel.strategy_name.as_deref().unwrap_or("of the policy"), duel.attacker_name, duel.range_m, duel.reason
                        ),
                    });
                } else if duel.action == DuelAction::OpenRange || duel.range_m < fight_min_m {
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
                            "duel open_range past {:.0} m against {} (range={:.0} m, dist={:.0} m): {}",
                            fight_min_m, duel.attacker_name, duel.range_m, dist, duel.reason
                        ),
                    });
                } else if in_weapon_range && (world.ws.leaping || self.is_leaping) {
                    // The gun fires once the Leap is over, which can have begun before the gun was online. A ship
                    // that the Leap has just taken up is not fast yet, and one that coasts may be.
                    self.clear_escape_fly();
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
                        });
                    }
                } else if in_weapon_range {
                    self.clear_escape_fly();
                    proposals.push(CommandProposal {
                        priority: 0,
                        goal_id: "P0:safety".into(),
                        resource: ResourceSlot::MinerOrWeapon,
                        command: ShipCommand::EngageTarget {
                            target_ball_id,
                            weapon_module_id: weapon_id,
                        },
                        reason: format!(
                            "duel fight_back against {} (range={:.0} m): {}",
                            duel.attacker_name, duel.range_m, duel.reason
                        ),
                    });
                } else {
                    self.clear_escape_fly();
                    proposals.push(CommandProposal {
                        priority: 0,
                        goal_id: "P0:safety".into(),
                        resource: ResourceSlot::HullMotion,
                        command: ShipCommand::Stop,
                        reason: format!(
                            "duel hold outside weapon range ({:.0} m > {:.0} m)",
                            duel.range_m, world.fitted_weapon_range_m
                        ),
                    });
                }
            } else if let Some((feral, target_ball_id, weapon_id)) = feral_fight {
                self.clear_escape_fly();
                let target_dist_m = world
                    .snap
                    .npcs
                    .iter()
                    .chain(&world.snap.aggressors)
                    .find(|s| s.ball_id == target_ball_id)
                    .map(|s| s.distance_m);
                let in_weapon_range = world.fitted_weapon_range_m <= 0.0
                    || target_dist_m.is_none_or(|d| d <= world.fitted_weapon_range_m);
                if world.ws.leaping || self.is_leaping {
                    if world.ws.leaping && world.fitted_leap_id.is_some() {
                        proposals.push(CommandProposal {
                            priority: 0,
                            goal_id: "P0:safety".into(),
                            resource: ResourceSlot::HullMotion,
                            command: ShipCommand::DeactivateLeap,
                            reason: format!("deactivate Leap to engage ferals: {}", feral.summary),
                        });
                    }
                } else if let Some(weapon_id) = weapon_id {
                    if in_weapon_range {
                        proposals.push(CommandProposal {
                            priority: 0,
                            goal_id: "P0:safety".into(),
                            resource: ResourceSlot::MinerOrWeapon,
                            command: ShipCommand::EngageTarget {
                                target_ball_id,
                                weapon_module_id: weapon_id,
                            },
                            reason: feral.summary.clone(),
                        });
                    } else if world.snap.speed > 2.0 {
                        proposals.push(CommandProposal {
                            priority: 0,
                            goal_id: "P0:safety".into(),
                            resource: ResourceSlot::HullMotion,
                            command: ShipCommand::Stop,
                            reason: format!(
                                "hold for closing ferals outside weapon range ({:.0} m > {:.0} m)",
                                target_dist_m.unwrap_or(0.0),
                                world.fitted_weapon_range_m
                            ),
                        });
                    }
                } else if world.snap.speed > 2.0 {
                    // Guns are fitted and powering online via P0:gun; hold steady instead of fleeing.
                    proposals.push(CommandProposal {
                        priority: 0,
                        goal_id: "P0:safety".into(),
                        resource: ResourceSlot::HullMotion,
                        command: ShipCommand::Stop,
                        reason: format!("hold while guns power on: {}", feral.summary),
                    });
                }
            } else if want_cast {
                self.clear_escape_fly();
                if world.ws.leaping && world.fitted_leap_id.is_some() {
                    proposals.push(CommandProposal {
                        priority: 0,
                        goal_id: "P0:safety".into(),
                        resource: ResourceSlot::HullMotion,
                        command: ShipCommand::DeactivateLeap,
                        reason: "deactivate Leap after clearing weapon range before escape cast"
                            .into(),
                    });
                }
                proposals.push(CommandProposal {
                    priority: 0,
                    goal_id: "P0:safety".into(),
                    resource: ResourceSlot::CastSlot,
                    command: ShipCommand::EscapeCast,
                    reason: format!("escape cast away ({contact_label})"),
                });
            } else if self.is_leaping && (self.is_driven || !self.leaps_on) {
                // A driven Leap in the sun that leads away from its shade is let go at once so
                // the next tick plans anew.
                let here = world.snap.position.unwrap_or(world.ws.pos);
                let shade_goal = match backup.as_ref().map(|b| &b.primitive) {
                    Some(BackupPrimitive::Shade { point, .. }) => Some(*point),
                    _ => None,
                };
                let leaping_mps = (self.engine_limit_mps.unwrap_or(0.0) * 1.5).max(LEAPING_MPS);
                let moving_away_in_sun = self.is_driven
                    && !self.leaps_on
                    && !self.from_someone
                    && !self.from_raiders
                    && world.snap.aggressors.is_empty()
                    && !world.snap.is_shaded(options.limits.sunlit_k)
                    && world.snap.max_speed.is_some_and(|mps| mps > leaping_mps)
                    && world.snap.speed >= AT_REST_MPS
                    && shade_goal.is_some_and(|goal| dot(world.ws.vel, sub(goal, here)) < 0.0);
                // Where the ship goes next shows from where the Leap has brought it.
                self.clear_escape_fly();
                if moving_away_in_sun {
                    proposals.push(CommandProposal {
                        priority: 0,
                        goal_id: "P0:safety".into(),
                        resource: ResourceSlot::HullMotion,
                        command: if world.fitted_leap_id.is_some() {
                            ShipCommand::DeactivateLeap
                        } else {
                            ShipCommand::Stop
                        },
                        reason: format!(
                            "let go of a Leap that leads away from shade ({contact_label})"
                        ),
                    });
                }
            } else if (self.rests_here && !self.leaps_on && !is_hot(&world.snap, &options.limits)) || stays_in_shade {
                // Nothing to do until the fight counts as over, or the ship has cooled down.
            } else if backup.is_some() || opens_range || forced_player_escape {
                let here = world.snap.position.unwrap_or(world.ws.pos);
                let to_open_space = matches!(
                    backup.as_ref().map(|b| &b.primitive),
                    Some(BackupPrimitive::Shade { occluder_ball_id, .. }) if occluder_ball_id.starts_with("cold-space:")
                );
                let (dest, is_away_leg) = if self.leaps_on {
                    (Some(far_escape_point(&world.ws, here)), true)
                } else if opens_range {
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
                                    || !world.snap.aggressors.is_empty()
                                    || forced_player_escape)
                            {
                                (Some(*escape_point), true)
                            } else {
                                (Some(*shade_point), false)
                            }
                        }
                        Some(BackupPrimitive::Hold) | None => {
                            if forced_player_escape {
                                (Some(far_escape_point(&world.ws, here)), true)
                            } else {
                                (world.nearest_shade_point(), false)
                            }
                        }
                    }
                };
                // The mission's own shaded goal is as good as another shade that is no nearer, and ends the trip. In an
                // escape that is, or was at any time, from somebody or something else than heat the ship goes where the
                // plan says, and so it does when the goal is in a place that the plan would avoid.
                let only_heat = !self.from_more_than_heat;
                let is_clear = |place: Vec3| {
                    let near_raider = |raider: Vec3| norm(sub(place, raider)) <= RAIDER_COMPANY_RANGE_M;
                    !point_in_kill_zone(place, &world.ws.kill_zones)
                        && !point_in_hazard_zone(place, &world.ws.hazard_zones)
                        && !world.ws.nearby_raiders.iter().any(|raider| raider.pos.is_some_and(near_raider))
                };
                let way_m = |place: Vec3| norm(sub(place, world.ws.rests()));
                let goal_shade = self.goal_shade.filter(|&goal| only_heat && !is_away_leg && is_clear(goal));
                let dest = match (dest, goal_shade) {
                    (Some(shade), Some(goal)) if way_m(goal) <= way_m(shade) => Some(goal),
                    _ => dest,
                };
                // Keep a sublight shade latch alive past 15 s as long as the ship keeps closing
                // distance (>= 50 m within the last 30 s), so multi-minute sublight flights inside
                // a structure never oscillate between clustered atlas shades. If a shade leg stalls
                // for 30 s without closing while still sunlit, record it for `no_shade` blacklisting
                // and drop the latch so the next tick tries the next candidate.
                const SHADE_PROGRESS_STEP_M: f64 = 50.0;
                const SHADE_STALL_TIMEOUT_MS: u64 = 30_000;
                let mut just_stalled_pt: Option<Vec3> = None;
                let mut stopped_away = false;
                let latch_alive = if let Some((latched_pt, ts)) = self.last_escape_fly {
                    let dist_now = self.route_left_m.unwrap_or_else(|| norm(sub(latched_pt, here)));
                    let rest_dist = norm(sub(latched_pt, world.ws.rests()));
                    let prog = self.escape_fly_progress.get_or_insert(EscapeFlyProgress {
                        started_ms: ts,
                        best_dist_m: dist_now.max(rest_dist),
                        best_dist_ms: ts,
                        last_dist_m: dist_now,
                        growing_ticks: 0,
                        is_away: is_away_leg,
                    });
                    let since_latch = world.now_ms.saturating_sub(prog.started_ms);
                    let in_sun = !world.snap.is_shaded(options.limits.sunlit_k);
                    let braking_from_leap = !world.ws.leaping
                        && world.ws.speed_mps
                            > world.ws.ship_params.cruise_speed_mps.max(20.0) * 1.1;
                    if !prog.is_away && in_sun && dist_now > 150.0 && !braking_from_leap {
                        if dist_now > prog.last_dist_m + 10.0 {
                            prog.growing_ticks = prog.growing_ticks.saturating_add(1);
                        } else {
                            prog.growing_ticks = 0;
                        }
                    } else {
                        prog.growing_ticks = 0;
                    }
                    prog.last_dist_m = dist_now;
                    let growing_in_sun =
                        !prog.is_away && in_sun && dist_now > 150.0 && prog.growing_ticks >= 2;
                    if growing_in_sun {
                        stopped_away = true;
                        self.clear_escape_fly();
                        false
                    } else {
                        // While still braking out of an aborted high-speed outbound Leap, the ship
                        // coasts farther before turning around; track that apex so the return leg is
                        // not misclassified as stalled before passing the initial pre-brake position.
                        if !prog.is_away
                            && self.route_left_m.is_none()
                            && dist_now > prog.best_dist_m
                            && (since_latch < 15_000 || world.ws.speed_mps > world.ws.ship_params.cruise_speed_mps.max(20.0) * 1.1)
                        {
                            prog.best_dist_m = dist_now.max(rest_dist);
                            prog.best_dist_ms = world.now_ms;
                        }
                        if dist_now + SHADE_PROGRESS_STEP_M <= prog.best_dist_m {
                            prog.best_dist_m = dist_now;
                            prog.best_dist_ms = world.now_ms;
                        }
                        let closing = !prog.is_away
                            && world.now_ms.saturating_sub(prog.best_dist_ms) < SHADE_STALL_TIMEOUT_MS;
                        if dist_now > 150.0 && ((prog.is_away && since_latch < 15_000) || closing) {
                            true
                        } else {
                            if !prog.is_away
                                && dist_now > 150.0
                                && !closing
                                && !world.ws.leaping
                                && in_sun
                            {
                                self.stalled_shade_point = Some(latched_pt);
                                just_stalled_pt = Some(latched_pt);
                                self.clear_escape_fly();
                            }
                            false
                        }
                    }
                } else {
                    false
                };
                if stopped_away {
                    let is_leaping_now = world.ws.leaping
                        || world.snap.max_speed.is_some_and(|mps| {
                            mps > (self.engine_limit_mps.unwrap_or(0.0) * 1.5).max(LEAPING_MPS)
                        });
                    proposals.push(CommandProposal {
                        priority: 0,
                        goal_id: "P0:safety".into(),
                        resource: ResourceSlot::HullMotion,
                        command: if is_leaping_now && world.fitted_leap_id.is_some() {
                            ShipCommand::DeactivateLeap
                        } else {
                            ShipCommand::Stop
                        },
                        reason: format!(
                            "stop escape moving away from shade in sunlight ({contact_label})"
                        ),
                    });
                } else {
                let fallback_latched = self
                    .last_escape_fly
                    .filter(|_| latch_alive)
                    .map(|(pt, _)| pt);
                // Do not immediately re-latch a shade point that just stalled on this tick before
                // the session blacklists it in `options.no_shade`.
                let dest = dest.filter(|pt| {
                    just_stalled_pt.is_none_or(|stalled| norm(sub(*pt, stalled)) > 150.0)
                });
                if let Some(candidate_point) = dest.or(fallback_latched) {
                    // Latch the active escape destination (15 s for away legs, or until arrival /
                    // 30 s stall for shade legs) so oscillating backup candidates cannot flip the
                    // ship or spam fly_to during a long sublight approach into shade. When latching
                    // a fresh `AwayThenShade` leg, vary its bearing/distance within the certified
                    // safe band so repeated escapes do not fly to a predictable point.
                    let (point, freshly_latched, since_issue_ms) = match self.last_escape_fly {
                        Some((latched_pt, ts)) if latch_alive => {
                            (latched_pt, false, world.now_ms.saturating_sub(ts))
                        }
                        Some((_, ts)) if world.now_ms.saturating_sub(ts) < 3_000 => {
                            // Even after arriving within 150 m, debounce re-issuing for 3 s so
                            // the ship can settle into shade instead of spamming fly_to at 1 Hz.
                            (candidate_point, false, world.now_ms.saturating_sub(ts))
                        }
                        _ => {
                            let chosen = if is_away_leg && !self.leaps_on {
                                let varied = vary_away_escape_point(
                                    candidate_point,
                                    here,
                                    &world.ws,
                                    &options.escape_memory.recent(),
                                    options.escape_memory.next_seed(),
                                );
                                let company = company_in(&world.ws, &world.snap, &options.limits);
                                let aside = company
                                    .filter(|_| steps_aside)
                                    .and_then(|company| place_aside(&company, &world.ws, here, varied));
                                let away = aside.unwrap_or(varied);
                                options.escape_memory.record(away);
                                away
                            } else {
                                candidate_point
                            };
                            self.last_escape_fly = Some((chosen, world.now_ms));
                            self.escape_fly_accepted = false;
                            self.escape_fly_progress = Some(EscapeFlyProgress {
                                started_ms: world.now_ms,
                                best_dist_m: norm(sub(chosen, here)).max(norm(sub(chosen, world.ws.rests()))),
                                best_dist_ms: world.now_ms,
                                last_dist_m: norm(sub(chosen, here)),
                                growing_ticks: 0,
                                is_away: is_away_leg,
                            });
                            (chosen, true, 0)
                        }
                    };
                    let dist = norm(sub(point, world.ws.rests()));
                    // Use the shared `ghost_world::safety_filter::escape_shade_uses_leap` decision
                    // so `way_into_shade` (aim), `backup.rs`/`rollout.rs` (simulation), and
                    // `arbiter.rs` (execution) always agree on Leap vs sublight.
                    let pure_shade = !is_away_leg
                        && !to_open_space
                        && !self.leaps_on
                        && !self.from_a_player
                        && world.snap.aggressors.is_empty();
                    let shade_backed_off =
                        pure_shade && self.shade_leap_backoff_active(world, here, point);
                    let leap_backed_off = self.indoors
                        || self.leap_permanently_refused
                        || world.now_ms < self.leap_backoff_until_ms
                        || shade_backed_off;
                    let emergency_leap = !leap_backed_off
                        && world.fitted_leap_id.is_some()
                        && ghost_world::safety_filter::escape_shade_uses_leap(
                            &world.ws,
                            dist,
                            pure_shade,
                            self.indoors,
                            Some(world.ws.cap_mj),
                        );
                    // Wait 5 s for Leap spool-up (0 -> >500 m/s) before re-issuing fly_to +
                    // activate_module so we never spam fly_to every tick while accelerating.
                    let need_reissue = freshly_latched
                        || (emergency_leap && !world.ws.leaping && since_issue_ms >= 5_000)
                        || (!world.ws.leaping && world.snap.speed < 15.0 && since_issue_ms >= 3_000);
                    // A Leap that no leg of the daemon's holds any more, as when its release was lost, ends only when it
                    // is told to, and until then the game takes no flight. The next tick plans from where that leads.
                    let leaping_mps = (self.engine_limit_mps.unwrap_or(0.0) * 1.5).max(LEAPING_MPS);
                    let strays = world.snap.max_speed.is_some_and(|mps| mps > leaping_mps)
                        && dot(world.ws.vel, sub(point, here)) < 0.0;
                    if strays {
                        self.clear_escape_fly();
                        proposals.push(CommandProposal {
                            priority: 0,
                            goal_id: "P0:safety".into(),
                            resource: ResourceSlot::HullMotion,
                            command: ShipCommand::Stop,
                            reason: format!("let go of a Leap that leads away from the goal of the escape ({contact_label})"),
                        });
                    } else if need_reissue {
                        self.last_escape_fly = Some((point, world.now_ms));
                        if freshly_latched && !is_away_leg && !to_open_space {
                            let speed_est = if emergency_leap {
                                world
                                    .ws
                                    .ship_params
                                    .leap_speed_mps
                                    .max(world.ws.ship_params.cruise_speed_mps)
                                    .max(50.0)
                            } else {
                                world.ws.ship_params.cruise_speed_mps.max(25.0)
                            };
                            options.log_decision(
                                "escape_shade_choice",
                                json!({
                                    "point": point,
                                    "distance_m": (dist * 10.0).round() / 10.0,
                                    "eta_s": ((dist / speed_est) * 10.0).round() / 10.0,
                                    "leap": emergency_leap,
                                    "contact": &contact_label,
                                    "internal_k": (world.snap.internal_k * 10.0).round() / 10.0,
                                    "external_k": (world.snap.external_k * 10.0).round() / 10.0,
                                }),
                            );
                        }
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
                            reason: if self.leaps_on {
                                format!("leap on, as a player could reach the ship before a cast ends ({contact_label})")
                            } else {
                                format!("escape toward shade ({dist:.0} m, leap={emergency_leap}, {contact_label})")
                            },
                        });
                    }
                } else {
                    self.clear_escape_fly();
                    if world.snap.speed >= 1.0 {
                        proposals.push(CommandProposal {
                            priority: 0,
                            goal_id: "P0:safety".into(),
                            resource: ResourceSlot::HullMotion,
                            command: ShipCommand::Stop,
                            reason: format!("hold safe stop ({contact_label})"),
                        });
                    }
                }
                }
            }

            let no_move_escape = proposals.is_empty()
                || proposals.iter().all(|p| matches!(p.command, ShipCommand::Stop));
            let pure_sunlight_no_route = matches!(
                world.chain_state,
                ChainState::Open { contact: SafetyContact::Cover, plan: None, .. }
                    | ChainState::Closed {
                        best_backup: BackupPlan { primitive: BackupPrimitive::Hold, .. },
                        ..
                    }
            ) && world.snap.aggressors.is_empty();
            let hot_in_sun_stuck = (self.rests_here || world.snap.speed < 1.0)
                && !self.leaps_on
                && self.last_escape_fly.is_none()
                && no_move_escape
                && pure_sunlight_no_route
                && is_hot(&world.snap, &options.limits);
            let non_combat_leap_blocked = (self.leap_permanently_refused || self.leap_refusal_streak >= 3)
                && !world.ws.threats.under_active_fire
                && !world.ws.threats.attacking_me
                && world.snap.aggressors.is_empty()
                && !is_hot(&world.snap, &options.limits)
                && !world.can_cast_away();
            if hot_in_sun_stuck || non_combat_leap_blocked {
                self.active = false;
                self.rests_here = false;
                self.clear_escape_fly();
                self.last_escape_error = None;
                self.stalled_shade_point = None;
                self.leap_refusal_streak = 0;
                self.has_fled = false;
                (self.from_someone, self.from_a_player) = (false, false);
                self.from_heat = false;
                self.from_policy_fight = false;
                self.grace_sample = None;
                self.fleeing_balls.clear();
                (self.gun_out, self.stepped_aside) = (false, false);
                let contact_label = self
                    .last_contact
                    .take()
                    .unwrap_or_else(|| "Heat".into());
                return EscapeTick::Resolved { drop_foreground: false, contact_label };
            }
            let has_escape_motion = proposals.iter().any(|p| {
                matches!(
                    p.command,
                    ShipCommand::FlyToPoint { .. }
                        | ShipCommand::EscapeCast
                        | ShipCommand::EngageTarget { .. }
                        | ShipCommand::DeactivateLeap
                        | ShipCommand::CancelDocking
                        | ShipCommand::Undock
                )
            });
            let above_cast_limit =
                world.snap.internal_k >= ghost_world::thermal::CAST_SAFE_START_K;
            let salves_only_heat_escape = self.from_heat
                && above_cast_limit
                && !self.from_someone
                && world.snap.aggressors.is_empty()
                && !world.ws.threats.under_active_fire
                && !world.ws.threats.attacking_me
                && !world.ws.threats.targeting_me
                && !has_escape_motion
                && !world.ws.leaping
                && !self.is_leaping
                && !self.leaps_on
                && self.last_escape_fly.is_none();
            if salves_only_heat_escape {
                self.salves_only = true;
                blocked.remove(&ResourceSlot::HullMotion);
                blocked.remove(&ResourceSlot::CargoTransfer);
                blocked.remove(&ResourceSlot::ShipSystem);
                for slot in world.industry.values() {
                    blocked.remove(&slot.resource());
                }
            }
            return EscapeTick::Active {
                proposals,
                blocked_slots: blocked,
                contact_label,
                reason,
            };
        }

        // The danger is over, or nothing helps against it. After an escape the ship cools down first, where it can.
        if self.active {
            let mut blocked = HashSet::new();
            blocked.insert(ResourceSlot::HullMotion);
            blocked.insert(ResourceSlot::MinerOrWeapon);
            blocked.insert(ResourceSlot::CastSlot);
            blocked.insert(ResourceSlot::CargoTransfer);
            // Whether a way into shade leads past those it left shows only from where its Leap has brought it.
            if (world.ws.leaping || self.is_leaping) && !ends_anywhere {
                // One that was to go on until the cast leads to no place.
                self.leaps_on = leapt_on && self.is_driven;
                let let_go = CommandProposal {
                    priority: 0,
                    goal_id: "P0:safety".into(),
                    resource: ResourceSlot::HullMotion,
                    command: ShipCommand::DeactivateLeap,
                    reason: "deactivate Leap, as nobody could come after the ship any more".into(),
                };
                return EscapeTick::Active {
                    proposals: Vec::from_iter(self.leaps_on.then_some(let_go)),
                    blocked_slots: blocked,
                    contact_label: "Cooldown".into(),
                    reason: "waiting for the end of the Leap".into(),
                };
            }
            if world.snap.overheat_at_k > 0.0
                && (world.snap.heat_grace > 0.0
                    || world.snap.heat_triggered
                    || world.snap.internal_k >= world.snap.overheat_at_k)
            {
                self.from_heat = true;
            }
            let shaded = world.snap.is_shaded(options.limits.sunlit_k);
            // Hold a recoverable heat escape in shade only until the ship is below overheat and
            // the Shell's heat effect is over; how cool a sunlit flight must start is decided by
            // pre-flight heat checks and `plan_flight`.
            let below_overheat = world.snap.overheat_at_k <= 0.0
                || world.snap.internal_k < world.snap.overheat_at_k;
            let mut grace_stalled = false;
            if self.from_heat
                && self.recoverable
                && shaded
                && below_overheat
                && !world.snap.heat_triggered
                && world.snap.heat_grace > 0.0
            {
                match self.grace_sample {
                    None => {
                        self.grace_sample = Some((world.snap.heat_grace, world.now_ms));
                    }
                    Some((prev_grace, prev_ms)) => {
                        if world.now_ms.saturating_sub(prev_ms) >= 5_000 {
                            if prev_grace - world.snap.heat_grace < 0.01 {
                                grace_stalled = true;
                            } else {
                                self.grace_sample = Some((world.snap.heat_grace, world.now_ms));
                            }
                        }
                    }
                }
            } else {
                self.grace_sample = None;
            }
            let shell_heat_over = !world.snap.heat_triggered
                && (world.snap.heat_grace <= 0.0 || grace_stalled);
            let cool = if self.from_heat && self.recoverable && shaded {
                below_overheat && shell_heat_over
            } else {
                below_overheat
            };
            // A ship that still coasts may only be passing through a shade.
            let stays = world.snap.speed < AT_REST_MPS || ends_anywhere;
            let not_cooling_in_shade = !shaded
                && world.snap.speed < AT_REST_MPS
                && world.snap.aggressors.is_empty();
            if (cool && stays) || !world.chain_state.is_closed() || not_cooling_in_shade {
                self.active = false;
                self.clear_escape_fly();
                self.last_escape_error = None;
                self.stalled_shade_point = None;
                self.leap_refusal_streak = 0;
                self.has_fled = false;
                (self.from_someone, self.from_a_player) = (false, false);
                self.from_heat = false;
                self.from_policy_fight = false;
                self.grace_sample = None;
                self.fleeing_balls.clear();
                (self.gun_out, self.stepped_aside) = (false, false);
                let drop_fg = !self.recoverable;
                self.recoverable = false;
                let contact_label = self
                    .last_contact
                    .take()
                    .unwrap_or_else(|| "Safety".into());
                return EscapeTick::Resolved { drop_foreground: drop_fg, contact_label };
            }
            // Once cooled below overheat with the Shell's heat effect over inside shade during a
            // heat escape whose flight target would carry the ship back out of this shade (or on a
            // stale non-combat escape flight), brake inside this shade instead of coasting out the
            // far side back into sunlight.
            let stale_shade_coast = self
                .last_escape_fly
                .is_some_and(|(_, issued_ms)| world.now_ms.saturating_sub(issued_ms) >= 30_000);
            let escape_fly_leaves_this_shade = self.last_escape_fly.is_some_and(|(target, _)| {
                world
                    .snap
                    .position
                    .is_some_and(|pos| norm(sub(target, pos)) > 1_500.0)
            });
            if shaded
                && !self.from_someone
                && world.snap.aggressors.is_empty()
                && world.snap.speed >= AT_REST_MPS
                && ((self.from_heat && cool && escape_fly_leaves_this_shade)
                    || (cool && stale_shade_coast))
            {
                self.clear_escape_fly();
            }
            let stop = CommandProposal {
                priority: 0,
                goal_id: "P0:safety".into(),
                resource: ResourceSlot::HullMotion,
                command: ShipCommand::Stop,
                reason: if !below_overheat {
                    format!(
                        "cooling in shade ({:.0} K -> <{:.0} K)",
                        world.snap.internal_k, world.snap.overheat_at_k
                    )
                } else if !cool {
                    format!(
                        "waiting for Shell heat effect to clear in shade (grace {:.0}%, triggered={})",
                        world.snap.heat_grace * 100.0,
                        world.snap.heat_triggered
                    )
                } else {
                    format!(
                        "braking in shade ({:.1} m/s, {:.0} K)",
                        world.snap.speed, world.snap.internal_k
                    )
                },
            };
            let need_stop = self.last_escape_fly.is_none()
                && world.snap.throttle.is_none_or(|t| t.abs() > 0.01);
            return EscapeTick::Active {
                // Its flight into the shade brakes the ship there. After a stop it might coast on out of the shade.
                proposals: Vec::from_iter(need_stop.then_some(stop)),
                blocked_slots: blocked,
                contact_label: "Cooldown".into(),
                reason: "waiting for thermal cooldown in shade".into(),
            };
        }

        EscapeTick::Nominal
    }
}

/// Accepts at most one order for each [`ResourceSlot`], the most urgent one, and none in a slot that P0 blocks. Only one
/// goal moves the ship, so the cast of a mission waits for the flight of a more urgent one.
pub fn arbitrate(
    mut proposals: Vec<CommandProposal>,
    blocked_slots: &HashSet<ResourceSlot>,
) -> Vec<CommandProposal> {
    proposals.sort_by(|a, b| a.priority.cmp(&b.priority).then_with(|| a.goal_id.cmp(&b.goal_id)));
    let mut winners: Vec<CommandProposal> = Vec::new();
    for order in proposals {
        // P0 Safety proposals may claim slots that are blocked for lower priorities.
        let is_blocked = order.priority > 0 && blocked_slots.contains(&order.resource);
        let is_taken = winners.iter().any(|win| {
            let both_move = win.resource.moves_ship() && order.resource.moves_ship();
            win.resource == order.resource || both_move && win.goal_id != order.goal_id
        });
        if !is_blocked && !is_taken {
            winners.push(order);
        }
    }
    winners
}

/// Returns the step name when `goal`'s active delegated step has its write-ahead `in_flight` flag
/// set (meaning a non-idempotent action was already sent when a disconnect hit). `CraftOrder` is
/// intentionally excluded because the daemon adopts in-flight printer jobs from live machine state
/// on rejoin.
pub(crate) fn current_in_flight_step_name(goal: &GoalKind) -> Option<String> {
    match goal {
        GoalKind::DelegatedStep { in_flight: true, step, .. } => Some(step.kind().to_owned()),
        GoalKind::Sequence { steps, cursor } => {
            steps.get(*cursor).and_then(current_in_flight_step_name)
        }
        _ => None,
    }
}

/// Deferred `goal_failed` for a script's most recent failed order, persisted in
/// `daemon_state.json` across restarts until the script calls `stuck(...)` (merging into one
/// message), issues a new `fly(...)` order (superseding), exits via `Release`, or loses/lapses its
/// ship claim (flushing `goal_failed` once).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PendingScriptFailure {
    pub goal_id: String,
    pub reason: String,
    pub error: String,
    pub payload: Value,
    #[serde(default)]
    pub claim_epoch: u64,
    #[serde(default)]
    pub recorded_ms: u64,
}

/// Level-triggered durable daemon state (`daemon_state.json`).
/// Persists ONLY what cannot be observed from live space: active goals, completed mission keys, and active printer
/// bindings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArbiterState {
    pub version: u32,
    pub goals: Vec<ActiveGoal>,
    #[serde(default)]
    pub completed_missions: BTreeSet<String>,
    /// Missions that failed or were rejected on the stack, mapped from `"{id}:{sha}"` to the error
    /// reason so `stack list` and `stack_skipped` report failure instead of completion.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub failed_missions: BTreeMap<String, String>,
    #[serde(default)]
    pub active_jobs: BTreeMap<String, u64>,
    /// Goal ID that booked each entry in `active_jobs` (`P1:fuel_print`, `P1:slug_print`,
    /// `P1:refine`, or a mission goal ID), so background printers never collect jobs left behind
    /// by another owner or a removed mission.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub active_job_owners: BTreeMap<String, String>,
    /// Most recently used escape coordinates (persisted across restarts/swaps so cold-space and
    /// `AwayThenShade` escapes do not repeat predictable destinations).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub recent_escape_points: Vec<Vec3>,
    /// The next rounds of missions that have left the stack, by the checksum of the mission, until they are due. The same
    /// mission may come back under another id.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub next_rounds: BTreeMap<String, NextRound>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wreck_clock: Option<WreckClock>,
    /// The [game client](RunOptions::instance_id) that was last stopped from drawing the game world.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stopped_drawing: Option<String>,
    /// The ship, by ball id, that a drill broke off from, until the escape or fight is over or it is gone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub breaks_off_from: Option<String>,
    /// Active ship hull claim held by a running script process (persisted across restarts).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub script_claim: Option<crate::script_ipc::ScriptClaim>,
    /// Monotonic counter incremented every time a different holder takes the ship (another script,
    /// owner stack mission, `--replace`, or `--stop`).
    #[serde(default)]
    pub claim_epoch: u64,
    /// Script IDs evicted by owner takeover, `--replace`, `--stop`, or another holder taking over
    /// after a lapsed claim.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub evicted_scripts: BTreeSet<String>,
    /// Persisted terminal outcomes keyed by `order_id` so orders survive restarts and never fly twice.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub order_outcomes: BTreeMap<String, crate::script_ipc::OrderOutcome>,
    /// Deferred `goal_failed` notices for scripts whose order failed, persisted so a killed script
    /// or daemon restart still delivers one `goal_failed` once its claim lapses or passes on.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub pending_script_failures: BTreeMap<String, PendingScriptFailure>,
    /// Tombstone set of `order_id`s whose full outcomes were pruned past `MAX_STORED_OUTCOMES`,
    /// distinguishing `order_pruned` (had it; do not resend) from `order_unknown` (never had it).
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub pruned_order_ids: BTreeSet<String>,
    /// True when the ship owner has taken manual/local control (flying by hand, writer lease taken
    /// by another controller, daemon stopped, or owner foreground stack mission) and has not yet
    /// explicitly handed control back via `gmind daemon hand-back`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub owner_held: bool,
    /// Human-readable reason for the current `owner_held` state.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner_held_reason: Option<String>,
    /// True while a cast started by this daemon is plotted, charging, or in transit; persisted in
    /// `daemon_state.json` so a reconnect/restart with an empty mission stack still aborts our own
    /// orphaned cast without touching an un-noted player cast.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub own_cast_active: bool,
    /// Pending post-mission, post-escape, or post-failure Displacement Shield raise reason,
    /// persisted in `daemon_state.json` so it survives daemon restarts and auto-update swaps.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raise_shield: Option<String>,
    /// True after a session disconnects unexpectedly (`Session::run` ended with an error) until
    /// post-rejoin recovery (module restoration and shield raise) completes on the next session.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub was_disconnected: bool,
    /// Last observed online module IDs per `ship_item_id`, persisted so a game drop that returns
    /// fitted modules offline can restore the ship's pre-drop online set automatically on rejoin.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub online_modules_by_ship: BTreeMap<u64, Vec<u64>>,
    /// Ship hull `ship_item_id`s already checked for a fitted online CHISTA module (type 99274),
    /// persisted so switching it back on by hand keeps it on for that hull across restarts.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub chista_checked_hulls: BTreeSet<u64>,
    /// Whether the ship's main power is off on purpose, for a `wait` with `power_off`, until it is seen to be back.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub power_off: bool,
    pub updated_ms: u64,
    /// The file that [`ArbiterState::save`] writes to, if there is one.
    #[serde(skip)]
    pub file: Option<PathBuf>,
    /// Active drop goods snapshotted when `P1:refine` started a salvage refine job.
    #[serde(skip)]
    pub(crate) pending_refine_drop: DropGoods,
    /// Unwanted bulk goods produced by a collected `P1:refine` salvage job, awaiting `P1:drop`.
    #[serde(skip)]
    pub(crate) drop_after_refine: DropGoods,
}

impl Default for ArbiterState {
    fn default() -> Self {
        Self {
            version: 1,
            goals: Vec::new(),
            completed_missions: BTreeSet::new(),
            failed_missions: BTreeMap::new(),
            active_jobs: BTreeMap::new(),
            active_job_owners: BTreeMap::new(),
            recent_escape_points: Vec::new(),
            next_rounds: BTreeMap::new(),
            wreck_clock: None,
            stopped_drawing: None,
            breaks_off_from: None,
            script_claim: None,
            claim_epoch: 0,
            evicted_scripts: BTreeSet::new(),
            order_outcomes: BTreeMap::new(),
            pending_script_failures: BTreeMap::new(),
            pruned_order_ids: BTreeSet::new(),
            owner_held: false,
            owner_held_reason: None,
            own_cast_active: false,
            raise_shield: None,
            was_disconnected: false,
            online_modules_by_ship: BTreeMap::new(),
            chista_checked_hulls: BTreeSet::new(),
            power_off: false,
            updated_ms: now_ms(),
            file: None,
            pending_refine_drop: DropGoods::default(),
            drop_after_refine: DropGoods::default(),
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
        // Record a terminal `outcome_unknown` outcome for any dropped script `order_id` so the next
        // `Poll` does not answer `order_unknown` and make the caller send the job a second time.
        let mut dropped_orders: Vec<(String, Option<String>)> = Vec::new();
        if let Some(goals) = state.get_mut("goals").and_then(Value::as_array_mut) {
            goals.iter_mut().filter_map(|goal| goal.get_mut("goal")).for_each(delegate_old_kinds);
            goals.retain(|goal| {
                if ActiveGoal::deserialize(goal).is_ok() {
                    return true;
                }
                if let Some(order_id) = goal["order_id"].as_str().filter(|id| !id.is_empty()) {
                    let script_id = goal["script_id"]
                        .as_str()
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned);
                    dropped_orders.push((order_id.to_owned(), script_id));
                }
                false
            });
        }
        let mut loaded: Self = serde_json::from_value(state).with_context(parsing)?;
        for (order_id, script_id) in dropped_orders {
            if !loaded.order_outcomes.contains_key(&order_id) {
                crate::script_ipc::record_outcome_tracked(
                    &mut loaded.order_outcomes,
                    &mut loaded.pruned_order_ids,
                    crate::script_ipc::OrderOutcome {
                        order_id,
                        state: crate::script_ipc::OrderState::Failed,
                        done: false,
                        reason: "outcome_unknown".to_owned(),
                        text: "saved goal could not be read after a gmind version change".to_owned(),
                        step: -1,
                        detail: None,
                        recorded_ms: now_ms(),
                    },
                );
            }
            if let Some(script_id) = script_id.as_deref() {
                loaded.refresh_script_claim_after_order(script_id);
            }
        }
        loaded.breaks_off_from = loaded.breaks_off_from.filter(|id| !id.is_empty());
        for goal in &mut loaded.goals {
            mark_recovered_in_flight(&mut goal.goal);
        }
        Ok(loaded)
    }

    pub fn save(&mut self) -> Result<()> {
        let Some(path) = &self.file else { return Ok(()) };
        self.updated_ms = now_ms();
        let text = serde_json::to_string_pretty(self)?;
        ghost_world::atomic_write_file(path, text.as_bytes())?;
        Ok(())
    }

    /// Sets the clock by the exchange of the wrecks around the ship, if there has been one since the last call, and has
    /// the rounds go that wait for new ones.
    pub(crate) fn note_exchange(&mut self, solar_system_id: u64, options: &RunOptions) {
        let Some(exchange) = options.signals.as_ref().and_then(|signals| signals.take_exchange()) else { return };
        let clock = WreckClock::set(self.wreck_clock.take(), solar_system_id, exchange);
        let every_s = clock.every_ms.map(|ms| ms / 1_000);
        let what = json!({"solar_system_id": solar_system_id, "at_ms": clock.last_ms, "every_s": every_s});
        options.log_decision("wreck_exchange", what);
        self.wreck_clock = Some(clock);
        for goal in &mut self.goals {
            if let Some(GoalKind::DelegatedStep { next: Some(next), .. }) = current_step_mut(&mut goal.goal)
                && next.solar_system_id == solar_system_id
            {
                next.due_ms = next.due_ms.min(exchange.at_ms);
            }
        }
    }

    /// Remembers the mission of a goal that completed cleanly, so that the stack file does not bring it back.
    pub(crate) fn remember(&mut self, goal: ActiveGoal) {
        let step_idx = goal.steps_done() as i64;
        let (mut outcome_text, mut outcome_detail) = craft_outcome_summary(&goal);
        if outcome_detail.is_none()
            && let Some(call_detail) = goal.steps().iter().rev().find_map(|s| {
                if let GoalKind::DelegatedStep { step, progress, .. } = s
                    && matches!(step.as_ref(), Step::Call { .. })
                    && !progress["call_result"].is_null()
                {
                    Some(progress["call_result"].clone())
                } else {
                    None
                }
            })
        {
            outcome_detail = Some(call_detail);
        }
        if shield_pending_raise(&goal) {
            if outcome_text.is_empty() {
                outcome_text = "shield raise pending cooldown".to_owned();
            } else {
                outcome_text.push_str("; shield raise pending cooldown");
            }
            match outcome_detail.as_mut().and_then(Value::as_object_mut) {
                Some(obj) => {
                    obj.insert("shield_pending_raise".to_owned(), json!(true));
                }
                None => {
                    outcome_detail = Some(json!({"shield_pending_raise": true}));
                }
            }
        }
        if let Some(order_id) = goal.order_id.clone() {
            crate::script_ipc::record_outcome_tracked(
                &mut self.order_outcomes,
                &mut self.pruned_order_ids,
                crate::script_ipc::OrderOutcome::done(order_id, outcome_text, step_idx, outcome_detail),
            );
        }
        if let Some(script_id) = goal.script_id.as_deref() {
            self.refresh_script_claim_after_order(script_id);
        }
        if let Some(sha) = goal.mission_sha256 {
            let key = format!("{}:{sha}", goal.id);
            self.failed_missions.remove(&key);
            self.completed_missions.insert(key);
        }
    }

    /// Remembers a failed or rejected mission with its error reason so `stack list` and `stack_skipped`
    /// show that it failed rather than completed, while still preventing automatic re-execution until
    /// it is removed or edited.
    pub(crate) fn remember_failed(&mut self, goal: ActiveGoal, error: &str) {
        self.remember_failed_with_detail(goal, error, None);
    }

    pub(crate) fn remember_failed_with_detail(
        &mut self,
        goal: ActiveGoal,
        error: &str,
        detail: Option<Value>,
    ) {
        let step_idx = goal.steps_done() as i64;
        if let Some(order_id) = goal.order_id.clone() {
            crate::script_ipc::record_outcome_tracked(
                &mut self.order_outcomes,
                &mut self.pruned_order_ids,
                crate::script_ipc::OrderOutcome::failed_with_detail(
                    order_id, error, step_idx, detail,
                ),
            );
        }
        if let Some(script_id) = goal.script_id.as_deref() {
            self.refresh_script_claim_after_order(script_id);
        }
        if let Some(sha) = goal.mission_sha256 {
            let key = format!("{}:{sha}", goal.id);
            self.completed_missions.remove(&key);
            self.failed_missions.insert(key, truncate_failure_reason(error));
        }
    }

    /// Updates `script_claim.has_active_order` and refreshes `last_seen_ms` when an order owned by
    /// `script_id` finishes, so the 5-minute silence lapse clock starts after the order completes.
    pub(crate) fn refresh_script_claim_after_order(&mut self, script_id: &str) {
        let still_active = self
            .goals
            .iter()
            .any(|g| g.script_id.as_deref() == Some(script_id) && !g.background);
        if let Some(claim) = &mut self.script_claim
            && claim.script_id == script_id
        {
            claim.has_active_order = still_active;
            claim.last_seen_ms = now_ms();
        }
    }

    /// True when a script currently holds a live (non-lapsed) ship claim.
    pub(crate) fn has_live_script_claim(&self) -> bool {
        self.script_claim
            .as_ref()
            .is_some_and(|c| !c.is_lapsed(now_ms(), crate::script_ipc::CLAIM_LAPSE_MS))
    }

    /// Drains any persisted `pending_script_failures` whose owning script has lost its ship claim
    /// (evicted, owner-held, epoch changed, another script holds the claim) or lapsed past
    /// `CLAIM_LAPSE_MS`.
    pub(crate) fn drain_orphaned_script_failures(
        &mut self,
        current_ms: u64,
    ) -> Vec<PendingScriptFailure> {
        if self.pending_script_failures.is_empty() {
            return Vec::new();
        }
        let lapsed_sids: Vec<String> = self
            .pending_script_failures
            .iter()
            .filter_map(|(sid, pending)| {
                let claim_still_live = match &self.script_claim {
                    Some(c) if c.script_id == *sid => {
                        !c.is_lapsed(current_ms, crate::script_ipc::CLAIM_LAPSE_MS)
                    }
                    Some(_) => false,
                    None => {
                        current_ms.saturating_sub(pending.recorded_ms)
                            <= crate::script_ipc::CLAIM_LAPSE_MS
                    }
                };
                let orphaned = self.evicted_scripts.contains(sid)
                    || self.owner_held
                    || self.claim_epoch != pending.claim_epoch
                    || !claim_still_live;
                orphaned.then(|| sid.clone())
            })
            .collect();
        let mut drained = Vec::with_capacity(lapsed_sids.len());
        for sid in lapsed_sids {
            if let Some(pf) = self.pending_script_failures.remove(&sid) {
                drained.push(pf);
            }
        }
        drained
    }

    /// Evicts any currently held script claim (on owner takeover, `--stop`, or `--replace`),
    /// removes its active foreground goals, records their outcomes under `reason`, and increments
    /// `claim_epoch`.
    pub(crate) fn evict_script_claim(&mut self, reason: &str, text: &str) -> Option<String> {
        let prev = self.script_claim.take();
        let evicted_id = prev.as_ref().map(|c| c.script_id.clone());
        if let Some(ref sid) = evicted_id {
            crate::script_ipc::remember_evicted(&mut self.evicted_scripts, sid.clone());
            self.claim_epoch = self.claim_epoch.saturating_add(1);
            let mut kept = Vec::with_capacity(self.goals.len());
            for goal in self.goals.drain(..) {
                if goal.script_id.as_deref() == Some(sid.as_str()) && !goal.background {
                    if let Some(order_id) = goal.order_id.clone() {
                        crate::script_ipc::record_outcome_tracked(
                            &mut self.order_outcomes,
                            &mut self.pruned_order_ids,
                            crate::script_ipc::OrderOutcome::refused(
                                order_id,
                                reason,
                                text,
                                goal.steps_done() as i64,
                            ),
                        );
                    }
                } else {
                    kept.push(goal);
                }
            }
            self.goals = kept;
        }
        evicted_id
    }

    /// Marks the ship as held by its owner (e.g. manual flight, ghub lease takeover, daemon stop,
    /// or owner foreground stack mission), evicting any active script claim and foreground orders
    /// with `owner_stopped`. Only an explicit owner hand-back clears `owner_held`.
    pub(crate) fn set_owner_held(&mut self, reason: &str) -> bool {
        let mut changed = false;
        if !self.owner_held || self.owner_held_reason.as_deref() != Some(reason) {
            self.owner_held = true;
            self.owner_held_reason = Some(reason.to_owned());
            changed = true;
        }
        if self.evict_script_claim("owner_stopped", reason).is_some() {
            changed = true;
        }
        changed
    }

    /// Explicitly returns ship control from the owner to scripts/co-pilots.
    pub fn clear_owner_held(&mut self) -> bool {
        let was_held = self.owner_held || self.owner_held_reason.is_some();
        self.owner_held = false;
        self.owner_held_reason = None;
        was_held
    }

    /// Cancels a single script-owned order (`order_id`) belonging to `script_id` (whether queued,
    /// in-flight foreground, or background) without releasing `script_id`'s claim or touching any
    /// other holder's orders. Returns `(outcome, was_active_foreground, state_changed)`.
    /// Marks a matching script order as cancelling (waiting for a live cast to abort or land)
    /// without removing it from `goals`. Returns `Some((steps_done, was_foreground))` when found.
    pub(crate) fn mark_script_order_cancelling(
        &mut self,
        script_id: &str,
        order_id: &str,
    ) -> Option<(usize, bool)> {
        let goal = self.goals.iter_mut().find(|g| {
            g.order_id.as_deref() == Some(order_id)
                && g.script_id.as_deref() == Some(script_id)
        })?;
        goal.cancelling = true;
        Some((goal.steps_done(), !goal.background))
    }

    /// Completes all goals marked `cancelling` once no cast is plotted or under way, recording a
    /// terminal `"cancelled"` outcome for each and returning `(script_id, order_id)` pairs.
    pub(crate) fn finish_cancelling_script_orders(&mut self) -> Vec<(String, String)> {
        use crate::script_ipc::{OrderOutcome, record_outcome_tracked};
        let mut finished = Vec::new();
        let mut idx = 0;
        while idx < self.goals.len() {
            if self.goals[idx].cancelling {
                let removed = self.goals.remove(idx);
                if let Some(order_id) = removed.order_id.clone() {
                    let outcome = OrderOutcome::refused(
                        &order_id,
                        "cancelled",
                        "order cancelled by script",
                        removed.steps_done() as i64,
                    );
                    record_outcome_tracked(
                        &mut self.order_outcomes,
                        &mut self.pruned_order_ids,
                        outcome,
                    );
                    let sid = removed.script_id.clone().unwrap_or_default();
                    if !sid.is_empty() {
                        self.refresh_script_claim_after_order(&sid);
                    }
                    finished.push((sid, order_id));
                }
            } else {
                idx += 1;
            }
        }
        finished
    }

    /// Requests a coordinator switch pause on an active goal by `goal_id` (shared between
    /// `ScriptRequest::SwitchOrder` and `CheckInReply::Switch`). Idempotent: repeating a switch
    /// request keeps the existing `until_ms` deadline without extending it.
    pub(crate) fn request_switch_for_goal(
        &mut self,
        goal_id: &str,
        to_job: Option<String>,
        reason: Option<String>,
        current_ms: u64,
    ) -> Option<(u64, bool)> {
        let goal = self.goals.iter_mut().find(|g| g.id == goal_id)?;
        if goal.cancelling {
            return None;
        }
        if let Some(existing) = &goal.pending_switch {
            return Some((existing.until_ms, false));
        }
        let wait_s = goal
            .switch_wait_s
            .filter(|s| s.is_finite() && *s > 0.0)
            .unwrap_or(crate::script_ipc::DEFAULT_SWITCH_WAIT_S);
        let until_ms = current_ms.saturating_add((wait_s * 1_000.0).round().max(1.0) as u64);
        let at_step = goal.completed_steps_count();
        goal.pending_switch = Some(PendingSwitch {
            to_job,
            reason,
            requested_ms: current_ms,
            until_ms,
            at_step,
            script_safe_point: false,
            stopped_at: None,
            safe_action: None,
            securing_since_ms: None,
            securing_best_shade_dm: None,
            securing_progress_ms: None,
        });
        Some((until_ms, true))
    }

    /// Handles a `ScriptRequest::SwitchOrder` with the same ownership/finished/unknown semantics as
    /// `cancel_script_order`. Returns `(ScriptResponse, state_changed)`.
    pub(crate) fn request_switch_order(
        &mut self,
        script_id: &str,
        claim_seq: Option<u64>,
        order_id: &str,
        to_job: Option<String>,
        reason: Option<String>,
        current_ms: u64,
    ) -> (crate::script_ipc::ScriptResponse, bool) {
        use crate::script_ipc::{OrderOutcome, ScriptResponse};
        let seq = self
            .script_claim
            .as_ref()
            .filter(|c| c.script_id == script_id)
            .map(|c| c.claim_seq)
            .or(claim_seq);
        if let Some(existing) = self.order_outcomes.get(order_id).cloned() {
            return (ScriptResponse::Outcome { outcome: existing, claim_seq: seq }, false);
        }
        if let Some(pos) = self
            .goals
            .iter()
            .position(|g| g.order_id.as_deref() == Some(order_id))
        {
            if self.goals[pos].script_id.as_deref() != Some(script_id) {
                return (
                    ScriptResponse::Outcome {
                        outcome: OrderOutcome::refused(
                            order_id,
                            "order_unknown",
                            "order does not belong to this script",
                            -1,
                        ),
                        claim_seq: seq,
                    },
                    false,
                );
            }
            let gid = self.goals[pos].id.clone();
            if let Some((until_ms, changed)) =
                self.request_switch_for_goal(&gid, to_job, reason, current_ms)
            {
                return (
                    ScriptResponse::Switching {
                        order_id: order_id.to_owned(),
                        until_ms,
                        claim_seq: seq,
                    },
                    changed,
                );
            }
            return (
                ScriptResponse::Pending {
                    order_id: order_id.to_owned(),
                    step: self.goals[pos].steps_done(),
                    claim_seq: seq,
                    reason: Some("cast_goes_on".to_owned()),
                },
                false,
            );
        }
        if self.pruned_order_ids.contains(order_id) {
            return (
                ScriptResponse::Outcome {
                    outcome: OrderOutcome::refused(
                        order_id,
                        "order_pruned",
                        "order was previously recorded and its outcome was pruned past retention cap",
                        -1,
                    ),
                    claim_seq: seq,
                },
                false,
            );
        }
        (
            ScriptResponse::Outcome {
                outcome: OrderOutcome::refused(
                    order_id,
                    "order_unknown",
                    "daemon has never seen this order_id",
                    -1,
                ),
                claim_seq: seq,
            },
            false,
        )
    }

    /// Records a script-marked `safe_point()` on any matching active goal of `script_id` that has
    /// a pending coordinator switch request.
    pub(crate) fn mark_script_safe_point(
        &mut self,
        script_id: &str,
        order_id: Option<&str>,
    ) -> SafePointMark {
        let goal = self.goals.iter_mut().find(|g| {
            g.script_id.as_deref() == Some(script_id)
                && order_id.is_none_or(|oid| g.order_id.as_deref() == Some(oid))
                && g.pending_switch.is_some()
        });
        let Some(goal) = goal else {
            return SafePointMark::default();
        };
        let Some(sw) = goal.pending_switch.as_mut() else {
            return SafePointMark::default();
        };
        let changed = !sw.script_safe_point;
        sw.script_safe_point = true;
        SafePointMark {
            switch_requested: true,
            to_job: sw.to_job.clone(),
            reason: sw.reason.clone(),
            changed,
        }
    }

    /// Cancels one active script order owned by `script_id` and records a terminal `"cancelled"`
    /// outcome without releasing the script's claim or touching any other holder's orders.
    pub(crate) fn cancel_script_order(
        &mut self,
        script_id: &str,
        order_id: &str,
    ) -> (crate::script_ipc::OrderOutcome, bool, bool) {
        use crate::script_ipc::{OrderOutcome, record_outcome_tracked};
        if let Some(existing) = self.order_outcomes.get(order_id).cloned() {
            return (existing, false, false);
        }
        if let Some(pos) = self
            .goals
            .iter()
            .position(|g| g.order_id.as_deref() == Some(order_id))
        {
            if self.goals[pos].script_id.as_deref() != Some(script_id) {
                return (
                    OrderOutcome::refused(
                        order_id,
                        "order_unknown",
                        "order does not belong to this script",
                        -1,
                    ),
                    false,
                    false,
                );
            }
            let removed = self.goals.remove(pos);
            let was_foreground = !removed.background;
            let outcome = OrderOutcome::refused(
                order_id,
                "cancelled",
                "order cancelled by script",
                removed.steps_done() as i64,
            );
            record_outcome_tracked(&mut self.order_outcomes, &mut self.pruned_order_ids, outcome.clone());
            self.refresh_script_claim_after_order(script_id);
            return (outcome, was_foreground, true);
        }
        if self.pruned_order_ids.contains(order_id) {
            return (
                OrderOutcome::refused(
                    order_id,
                    "order_pruned",
                    "order was previously recorded and its outcome was pruned past retention cap",
                    -1,
                ),
                false,
                false,
            );
        }
        (
            OrderOutcome::refused(
                order_id,
                "order_unknown",
                "daemon has never seen this order_id",
                -1,
            ),
            false,
            false,
        )
    }
}

fn truncate_failure_reason(error: &str) -> String {
    const MAX_CHARS: usize = 240;
    let trimmed = error.trim();
    if trimmed.chars().count() <= MAX_CHARS {
        trimmed.to_owned()
    } else {
        let mut out: String = trimmed.chars().take(MAX_CHARS - 3).collect();
        out.push_str("...");
        out
    }
}

/// Makes a step of what older versions have saved as a goal of its own, and a flight of their other ways to fly, so that
/// a mission goes on where it was.
fn delegate_old_kinds(goal: &mut Value) {
    if let Some(steps) = goal.get_mut("steps").and_then(Value::as_array_mut) {
        return steps.iter_mut().for_each(delegate_old_kinds);
    }
    if let Some(flight) = goal.get("step").and_then(flight_for_old_kind) {
        goal["step"] = flight;
        return;
    }
    let step = match goal["kind"].as_str() {
        Some("fly_to_point") => json!({"do": "flight", "to": "point", "point": goal["point"], "gap": goal["gap_m"]}),
        Some("seek_shade") => json!({"do": "flight", "to": "shade"}),
        Some("undock") => json!({"do": "undock"}),
        Some("refuel") => json!({
            "do": "refuel",
            "amount": goal["amount"],
            "fuel_type": goal["fuel_type"],
            "floor_kg": goal["target_kg"],
            "to_kg": goal["explicit_to_kg"],
        }),
        Some("use_item") => json!({"do": "use", "type": goal["item_type"]}),
        Some("jump_gate") => json!({"do": "jump", "gate_to": goal["gate_to"], "target": goal["target_ball_id"]}),
        _ => return,
    };
    *goal = json!({
        "kind": "delegated_step",
        "step": step,
        "completed": goal["completed"] == true,
        "progress": goal["origin_system_id"],
    });
}

fn goal_priority(in_stack: u32) -> u8 {
    in_stack.try_into().unwrap_or(u8::MAX)
}

/// Lifts a mission's typed `Step` list into a level-triggered `ActiveGoal` for the arbiter.
pub fn mission_to_active_goal(
    mission_id: &str,
    priority: u32,
    mission_sha: &str,
    steps: &[MissionStep],
) -> Option<ActiveGoal> {
    let mut lifted: Vec<GoalKind> = steps.iter().map(|ms| lift(&ms.step)).collect();
    let goal = match lifted.len() {
        0 => return None,
        1 => lifted.remove(0),
        _ => GoalKind::Sequence { steps: lifted, cursor: 0 },
    };
    let parked_ok = steps.iter().enumerate().filter_map(|(at, ms)| Some((at, ms.risk.parked_ok? as usize)));
    let parked_ok: BTreeMap<_, _> = parked_ok.collect();
    Some(ActiveGoal {
        execution_id: None,
        assignment_id: None,
        order_id: None,
        script_id: None,
        id: mission_id.to_owned(),
        priority: goal_priority(priority),
        mission_sha256: Some(mission_sha.to_owned()),
        background: steps.iter().all(|ms| ms.step.is_background()) && parked_ok.is_empty(),
        requires: Requirements::default(),
        parked_ok,
        allowed_scopes: Vec::new(),
        when_attacked: None,
        max_death_chance: None,
        raider_outlook_s: None, loot_kills: None, max_gear_loss_chance: None,
        avoid_zones: Vec::new(),
        override_escape: false,
        shield_on_failure: false,
        fuel_reserve_kg: None,
        return_casts: None,
        max_shell_injuries: None,
        on_stranger: None,
        on_escape: None,
        check_in_every_s: None,
        stuck_after_check_ins: None,
        switch_wait_s: None,
        max_online_leaps: None,
        pending_switch: None,
        allow_attack_player: false,
        cancelling: false,
        was_home: false,
        last_can_ball_id: None,
        merged_section_ids: Vec::new(),
        delivered_section_id: None,
        goal,
    })
}

/// True when a stacked mission file path comes from a remote co-pilot (`.../copilot/npub1...`).
fn is_copilot_mission_source(source: Option<&str>) -> bool {
    source.is_some_and(|src| {
        let comps: Vec<_> = Path::new(src)
            .components()
            .map(|c| c.as_os_str().to_string_lossy().into_owned())
            .collect();
        comps
            .windows(2)
            .any(|w| w[0] == "copilot" && w[1].starts_with("npub1"))
    })
}

/// The goal of a mission that a stack lists.
pub(crate) fn stacked_goal(sm: &StackedMission, sha: &str, overlay: &crate::overlay::LocalOverlay) -> Option<ActiveGoal> {
    let steps = sm.mission.steps_with_system();
    let goal = mission_to_active_goal(&sm.id, sm.priority, sha, &steps)?;
    let has_fight_opts = sm.mission.when_attacked.is_some()
        || sm.mission.max_death_chance.is_some()
        || sm.mission.raider_outlook_s.is_some()
        || sm.mission.loot_kills.is_some()
        || sm.mission.max_gear_loss_chance.is_some()
        || sm.mission.override_escape
        || sm.mission.on_stranger.is_some()
        || sm.mission.on_escape.is_some();
    let allow_attack_player = !is_copilot_mission_source(sm.source.as_deref())
        || sm.mission
            .needed_rights_for_overlay(overlay)
            .contains(&crate::step::Right::AttackPlayer);
    Some(ActiveGoal {
        assignment_id: sm.assignment_id.clone(),
        background: goal.background && !has_fight_opts,
        requires: sm.mission.requires.clone(),
        allowed_scopes: crate::mission::derive_mission_permissions(&sm.mission.steps)
            .0
            .into_iter()
            .collect(),
        when_attacked: sm.mission.when_attacked,
        max_death_chance: sm.mission.max_death_chance,
        raider_outlook_s: sm.mission.raider_outlook_s,
        loot_kills: sm.mission.loot_kills,
        max_gear_loss_chance: sm.mission.max_gear_loss_chance,
        avoid_zones: sm.mission.avoid_zones.clone(),
        override_escape: sm.mission.override_escape,
        shield_on_failure: sm.mission.shield_on_failure,
        fuel_reserve_kg: sm.mission.fuel_reserve_kg,
        return_casts: sm.mission.return_casts,
        max_shell_injuries: sm.mission.max_shell_injuries,
        on_stranger: sm.mission.on_stranger.clone(),
        on_escape: sm.mission.on_escape.clone(),
        check_in_every_s: sm.mission.check_in_every_s,
        stuck_after_check_ins: sm.mission.stuck_after_check_ins,
        switch_wait_s: sm.mission.switch_wait_s,
        max_online_leaps: sm.mission.max_online_leaps,
        allow_attack_player,
        ..goal
    })
}


/// The loop itself waits and works the machines, and `runner::execute_step` does everything else.
fn lift(step: &Step) -> GoalKind {
    match step {
        Step::Wait { seconds, reason, until, power_off } => GoalKind::WaitUntil {
            duration_ms: (*seconds * 1000.0).max(0.0) as u64,
            until_ms: None,
            reason: reason.clone(),
            until: until.clone(),
            power_off: *power_off,
        },
        Step::Recharge { to } => GoalKind::RechargeCap { target_mj: *to, stays: None },
        Step::Craft { module, module_id, recipe_id, runs, keep, fit, leave } => {
            let machine_key = match (module, module_id) {
                (Some(target), _) => module_target_machine_key(target),
                (None, Some(id)) => format!("id:{id}"),
                (None, None) => "type:printer".into(),
            };
            let runs_u32 = runs.unwrap_or(1).clamp(1, u32::MAX as u64) as u32;
            GoalKind::CraftOrder {
                machine_key,
                recipe_id: *recipe_id,
                runs: runs_u32,
                requested_runs: runs_u32,
                keep: keep.clone(),
                target_batches: 1,
                completed_batches: 0,
                batch_started: false,
                rest: 0,
                runs_made: 0,
                clipped_to_stock: false,
                fit: *fit,
                leave: *leave,
                facility_cap: None,
                active_slot_key: None,
                in_flight: false,
                recovered_in_flight: false,
            }
        }
        Step::FinishOrders { jettison_uncollectable, .. } => GoalKind::FinishOrders {
            jettison_uncollectable: *jettison_uncollectable,
            skipped_machines: Vec::new(),
            logged_other_machines: Vec::new(),
        },
        step => GoalKind::DelegatedStep {
            step: Box::new(step.clone()),
            completed: false,
            next: None,
            progress: Value::Null,
            in_flight: false,
            recovered_in_flight: false,
        },
    }
}

fn mark_recovered_in_flight(kind: &mut GoalKind) {
    match kind {
        GoalKind::CraftOrder { in_flight, recovered_in_flight, .. }
        | GoalKind::DelegatedStep { in_flight, recovered_in_flight, .. } => {
            if *in_flight {
                *recovered_in_flight = true;
            }
        }
        GoalKind::Sequence { steps, .. } => {
            for s in steps {
                mark_recovered_in_flight(s);
            }
        }
        _ => {}
    }
}

/// Steps that spend irreversible resources or mutate external state such that blind re-execution
/// after a mid-step daemon kill could act twice (`can_put`, `laid_cast`, `detach_section`, etc.).
pub(crate) fn step_is_non_idempotent(step: &Step) -> bool {
    matches!(
        step,
        Step::CanPut { .. }
            | Step::LaidCast { .. }
            | Step::DetachSection { .. }
            | Step::MergeSection { .. }
            | Step::CreateCrown { .. }
            | Step::CrownShell { .. }
            | Step::Respawn { .. }
    )
}

/// Marks the active sub-step of `win.goal_id` as `in_flight = true` right before `Session::execute`
/// saves `daemon_state.json` and dispatches the command to the game.
pub(crate) fn mark_goal_in_flight(goals: &mut [ActiveGoal], win: &CommandProposal) {
    let Some(goal) = goals.iter_mut().find(|g| g.id == win.goal_id) else {
        return;
    };
    let Some(active) = current_step_mut(&mut goal.goal) else {
        return;
    };
    match (&win.command, active) {
        (ShipCommand::StartCraft { .. }, GoalKind::CraftOrder { in_flight, .. }) => {
            *in_flight = true;
        }
        (
            ShipCommand::ExecuteStep { step, .. },
            GoalKind::DelegatedStep { in_flight, .. },
        ) if step_is_non_idempotent(step) => {
            *in_flight = true;
        }
        _ => {}
    }
}

/// Clears `in_flight` on `goal_id`'s active sub-step once the game has answered (success or error).
pub(crate) fn clear_goal_in_flight(goals: &mut [ActiveGoal], goal_id: &str) {
    let Some(goal) = goals.iter_mut().find(|g| g.id == goal_id) else {
        return;
    };
    if let Some(
        GoalKind::CraftOrder { in_flight, recovered_in_flight, .. }
        | GoalKind::DelegatedStep { in_flight, recovered_in_flight, .. },
    ) = current_step_mut(&mut goal.goal)
    {
        *in_flight = false;
        *recovered_in_flight = false;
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

/// Checks whether a `list_industry` reply already shows the newly started job on `module_id`
/// with `seconds_left` (or already `ready`), so fleet logs carry the job's finish window before a
/// `leave: true` craft moves on to `board_ship` or another step.
fn list_industry_shows_started_job(ind: &Value, module_id: &Value, recipe_id: u64) -> bool {
    let id_str = |v: &Value| {
        v.as_u64()
            .map(|n| n.to_string())
            .or_else(|| v.as_str().map(str::to_owned))
    };
    let want_id = id_str(module_id);
    ind["modules"].as_array().into_iter().flatten().any(|m| {
        let id_match = m.get("module_id") == Some(module_id)
            || want_id.is_some() && id_str(&m["module_id"]) == want_id;
        if !id_match {
            return false;
        }
        let job = &m["job"];
        let recipe_ok = job["recipe_id"].as_u64().is_none_or(|r| r == recipe_id);
        let state = job["state"].as_str().unwrap_or("");
        recipe_ok
            && ((matches!(state, "running" | "active" | "in_progress")
                && job["seconds_left"].as_f64().is_some())
                || matches!(state, "ready" | "complete" | "done"))
    })
}

/// Polls `list_industry` after a `leave: true` craft starts so the ship log receives one answer
/// from this hull showing the new run and its `seconds_left` before the mission advances. Never
/// fails the mission if `list_industry` errors or lags past the bounded retry window.
async fn refresh_industry_after_leave_craft(
    client: &mut impl GhostClient,
    module_id: &Value,
    recipe_id: u64,
    options: &RunOptions,
) {
    let step = if options.poll_interval.is_zero() {
        std::time::Duration::ZERO
    } else {
        options.poll_interval.clamp(
            std::time::Duration::from_millis(100),
            std::time::Duration::from_millis(500),
        )
    };
    for attempt in 0..4 {
        match client.call("list_industry", json!({})).await {
            Ok(ind) if list_industry_shows_started_job(&ind, module_id, recipe_id) => return,
            Ok(_) if attempt + 1 < 4 => {
                if !step.is_zero() {
                    #[allow(clippy::disallowed_methods)]
                    tokio::time::sleep(step).await;
                }
            }
            Ok(_) | Err(_) => return,
        }
    }
}

/// Carries out an order. The answer is the game's, or what a step has found.
pub(crate) async fn execute_arbiter_command(
    client: &mut impl GhostClient,
    world: &ArbiterWorld,
    cmd: &ShipCommand,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<Value> {
    if let ShipCommand::ExecuteStep {
        step,
        known_wrecks,
        drill_reach_m,
        drill_standoff_m,
        has_following_drill,
        next_drill_pilot,
    } = cmd
    {
        let options = RunOptions {
            known_wrecks: known_wrecks.clone(),
            drill_reach_m: *drill_reach_m,
            drill_standoff_m: *drill_standoff_m,
            has_following_drill: *has_following_drill,
            next_drill_pilot: *next_drill_pilot,
            ..options.clone()
        };
        return gmind_spec::run_options::on_heap(|| {
            fly_step(client, step, baseline_hull_damage, options)
        })
        .await;
    }
    gmind_spec::run_options::on_heap(|| {
        execute_arbiter_command_other(client, world, cmd, baseline_hull_damage, options)
    })
    .await
}

async fn execute_arbiter_command_other(
    client: &mut impl GhostClient,
    world: &ArbiterWorld,
    cmd: &ShipCommand,
    baseline_hull_damage: f64,
    options: &RunOptions,
) -> Result<Value> {
    match cmd {
        ShipCommand::Stop => client.call("stop", json!({})).await,
        ShipCommand::SetShipPower { powered } => client.call("set_ship_power", json!({"on": powered})).await,
        ShipCommand::SwitchGun { module_ids, online } => {
            // The game rejects mutating calls inside a JSON-RPC batch; send each switch individually.
            // Record partial successes so session.rs notes every gun that actually switched.
            let mut switched = Vec::with_capacity(module_ids.len());
            let mut last_err = None;
            for id in module_ids {
                let order = json!({"module_id": id, "online": online});
                match client.call("set_module_online", order).await {
                    Ok(_) => switched.push(id.clone()),
                    Err(err) => last_err = Some(err),
                }
            }
            if switched.is_empty()
                && let Some(err) = last_err
            {
                return Err(err);
            }
            Ok(json!({"switched": switched}))
        }
        ShipCommand::SwitchChistaOffline { module_ids, .. } => {
            let mut switched = Vec::with_capacity(module_ids.len());
            let mut last_err = None;
            for id in module_ids {
                let order = json!({"module_id": id, "online": false});
                match client.call("set_module_online", order).await {
                    Ok(_) => switched.push(id.clone()),
                    Err(err) => last_err = Some(err),
                }
            }
            if let Some(err) = last_err {
                return Err(err);
            }
            Ok(json!({"switched": switched}))
        }
        ShipCommand::CastAbort => client.call("cast_abort", json!({})).await,
        ShipCommand::CancelDocking => client.call("cancel_docking", json!({})).await,
        ShipCommand::Undock => {
            let res = match crate::exec::dock::undock(client, options).await {
                Ok(res) => res,
                Err(err) => {
                    if crate::exec::dock::docked(client).await {
                        return Err(err);
                    }
                    json!({"docked": false, "note": err.to_string()})
                }
            };
            crate::exec::flight::wait_for_flight_unsuppressed(client, options).await;
            Ok(res)
        }
        ShipCommand::UseConsumable { type_name } => use_item(client, type_name).await,
        // The daemon loop flies the Leap itself (`LeapLeg`) once this has the ship turning.
        ShipCommand::FlyToPoint {
            point,
            distance,
            go_around,
            ..
        } => {
            let (leg_point, final_leg) = match world.snap.position {
                Some(here) => leg_toward(here, *point),
                None => (*point, true),
            };
            let leg_distance = if final_leg { *distance } else { 50.0 };
            let flight = json!({
                "ball_id": 0,
                "x": leg_point[0],
                "y": leg_point[1],
                "z": leg_point[2],
                "distance": leg_distance,
                "go_around": go_around,
            });
            match order_flight(client, flight.clone()).await {
                Ok(res) => Ok(res),
                Err(_) if options.has_pending_beam_stops() => {
                    options.drain_pending_beam_stops(client).await;
                    order_flight(client, flight).await
                }
                Err(err) => Err(err),
            }
        }
        ShipCommand::DeactivateLeap => {
            let leap_id = crate::exec::leap::kept_online_leap_id(
                client,
                world.snap.ship_ball_id.as_deref(),
                world.fitted_leap_id.clone(),
            );
            match leap_id {
                Some(id) => {
                    let leaping_mps =
                        (world.ws.ship_params.cruise_speed_mps * 1.5).max(LEAPING_MPS);
                    gmind_spec::helm::release_leap(client, &id, leaping_mps, true).await;
                    Ok(json!({"released": true, "module_id": id}))
                }
                None => Ok(Value::Null),
            }
        }
        ShipCommand::EscapeCast => {
            let label = Box::pin(cast_away(client, &world.ws, options)).await?;
            let _ = client.call("stop", json!({})).await;
            options.drain_pending_beam_stops(client).await;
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
            exact_runs,
        } => {
            let slot = world
                .find_printer(machine_key)
                .with_context(|| format!("printer slot \"{machine_key}\" not found"))?;
            let started = start_job_with_exact(
                client,
                &slot.module_id,
                *recipe_id,
                Some(u64::from(*runs)),
                keep,
                *exact_runs,
                options,
            )
            .await?;
            if *exact_runs {
                refresh_industry_after_leave_craft(client, &slot.module_id, *recipe_id, options).await;
            }
            Ok(started)
        }
        ShipCommand::CollectCraft {
            machine_key,
            fit,
            collect_mode,
            ..
        } => {
            let slot = world
                .find_printer(machine_key)
                .with_context(|| format!("printer slot \"{machine_key}\" not found"))?;
            if matches!(collect_mode, CollectMode::LeaveInMachine) {
                let detail = json!({"left_in_machine": true, "module_id": slot.module_id});
                options.log_decision("craft_left_in_machine", detail.clone());
                return Ok(detail);
            }
            let mut try_fit_collected = *fit;
            let mut direct_fit_err: Option<String> = None;
            if *fit {
                match crate::exec::fit::fit_from_machine(
                    client,
                    &slot.module_id,
                    options.poll_interval,
                )
                .await
                {
                    Ok(Some((spot, result))) => {
                        let detail = json!({
                            "fitted_from_machine": true,
                            "module_id": slot.module_id,
                            "spot": spot,
                            "result": result,
                        });
                        options.log_decision("craft_fitted_from_machine", detail.clone());
                        return Ok(detail);
                    }
                    Ok(None) => {
                        // No interior fit spot on the hull; fall back to collecting into cargo.
                        try_fit_collected = false;
                    }
                    Err(err) => {
                        let why = err.to_string();
                        options.log_decision(
                            "craft_direct_fit_fallback",
                            json!({"module_id": slot.module_id, "reason": why}),
                        );
                        direct_fit_err = Some(why);
                    }
                }
            }
            match collect_output(client, &slot.module_id, options).await {
                Ok(collected) => {
                    if try_fit_collected && !collected.is_null() {
                        fit_collected(client, &collected).await;
                    }
                    Ok(collected)
                }
                Err(err) if direct_fit_err.is_some() && !crate::exec::craft::is_deliver_only_error(&err) => {
                    let fit_why = direct_fit_err.unwrap_or_default();
                    Err(err.context(format!(
                        "direct fit from machine {} failed ({fit_why}); fallback collect_output also failed",
                        slot.module_id
                    )))
                }
                Err(err) if crate::exec::craft::is_deliver_only_error(&err) => match collect_mode {
                    CollectMode::DeliverSection | CollectMode::JettisonUncollectable => {
                        let builder_id = slot
                            .module_id
                            .as_u64()
                            .or_else(|| slot.module_id.as_str().and_then(|s| s.parse().ok()))
                            .with_context(|| format!("builder module_id is not a u64: {}", slot.module_id))?;
                        let deliver = Step::DeliverSection {
                            module: ModuleTarget::ById(builder_id),
                            section_id: None,
                            connector_id: None,
                            item_connector: None,
                            rotation: None,
                        };
                        let delivered = fly_step(client, &deliver, baseline_hull_damage, options.clone()).await?;
                        options.log_decision(
                            "craft_delivered_section",
                            json!({
                                "module_id": slot.module_id,
                                "new_section_id": delivered["new_section_id"],
                                "port": delivered["port"],
                            }),
                        );
                        Ok(delivered)
                    }
                    CollectMode::HandoffSection => {
                        let detail = json!({"deliver_only": true, "module_id": slot.module_id});
                        options.log_decision("craft_deliver_only", detail.clone());
                        Ok(detail)
                    }
                    CollectMode::Standard | CollectMode::LeaveInMachine => Err(err),
                },
                Err(err)
                    if matches!(collect_mode, CollectMode::JettisonUncollectable)
                        && err
                            .to_string()
                            .contains(crate::exec::craft::CRAFT_OUTPUT_TOO_LARGE_PREFIX) =>
                {
                    let ejected = client
                        .call("jettison_industry_items", json!({"module_id": slot.module_id}))
                        .await?;
                    crate::exec::can::record_jettison(options);
                    options.log_decision(
                        "craft_jettisoned_uncollectable",
                        json!({
                            "module_id": slot.module_id,
                            "result": ejected,
                        }),
                    );
                    Ok(ejected)
                }
                Err(err) => Err(err),
            }
        }
        ShipCommand::Jettison { item_ids, .. } => {
            let reply = client.call("jettison", json!({"item_ids": item_ids})).await?;
            crate::exec::can::record_jettison(options);
            Ok(reply)
        }
        ShipCommand::RepairHull => {
            repair_hull(client, &world.snap, options).await.map(|()| Value::Null)
        }
        ShipCommand::StopRepair { module_id } => {
            client.call("deactivate_module", json!({"module_id": module_id})).await
        }
        ShipCommand::EngageTarget {
            target_ball_id,
            weapon_module_id,
        } if world.fitted_weapon_aimed => {
            shoot_back(client, weapon_module_id, target_ball_id, fight_moves(world), world.snap.capacitor, options).await
        }
        ShipCommand::EngageTarget {
            target_ball_id,
            weapon_module_id,
        } => {
            let has_never = options.overlay.has_any_never_attack();
            let snap_ship = world
                .snap
                .all_players
                .iter()
                .chain(&world.snap.aggressors)
                .chain(&world.snap.npcs)
                .find(|ship| ship.ball_id == *target_ball_id);
            if let Some(ship) = snap_ship {
                if !ship.npc {
                    if ship.empty_hull {
                        anyhow::bail!("target {target_ball_id} is an empty hull");
                    }
                    if ship.tribe_member {
                        anyhow::bail!("pilot {} is a member of our tribe", ship.pilot_id.unwrap_or(0));
                    }
                    if let Some(id) = ship.pilot_id.filter(|id| options.overlay.is_never_attack(*id)) {
                        anyhow::bail!("pilot {id} is on never_attack");
                    }
                    if has_never && ship.pilot_id.is_none() {
                        anyhow::bail!("target {target_ball_id}'s pilot_id is not told while never_attack is set");
                    }
                }
            } else if has_never {
                anyhow::bail!("target {target_ball_id} is not in list_ships while never_attack is set");
            }
            let ships = client.call("list_ships", json!({})).await?;
            let listed = ships["ships"].as_array().map_or(&[][..], Vec::as_slice);
            let target_is_npc = listed
                .iter()
                .find(|s| ghost_world::shapes::parse_id_string(&s["ball_id"]).as_deref() == Some(target_ball_id.as_str()))
                .is_some_and(|s| s["npc"] == true);
            if !target_is_npc && client.kept().is_some() {
                crate::friends::refresh_tribe_now(client, options.limits.self_character_id)
                    .await
                    .context("could not list tribe members before firing")?;
            }
            let all_never = options.overlay.all_never_attack_ids();
            let never_slice = (!all_never.is_empty()).then_some(all_never.as_slice());
            let tribe_members = crate::friends::cached_tribe_members(client);
            if let Some(why) =
                crate::safety::fire_back_refusal(listed, target_ball_id, never_slice, tribe_members.as_ref())
            {
                anyhow::bail!("{why}");
            }
            let _ = client
                .call("lock_target", json!({"ball_id": target_ball_id}))
                .await;
            let _ = client
                .call("select_target", json!({"ball_id": target_ball_id}))
                .await;
            client.call("activate_module", json!({"module_id": weapon_module_id})).await
        }
        ShipCommand::ExecuteStep { .. } => unreachable!("handled in execute_arbiter_command"),
    }
}

/// How the ship moves while it fights the attacker of the duel by the strategy that the policy gives for them, which takes
/// a gun that the ship aims and a Leap. `None` where the policy gives none.
pub(crate) fn fight_moves(world: &ArbiterWorld) -> Option<FightMoves> {
    let duel = world.active_duel_assessment.as_ref().filter(|duel| !duel.strategy.is_empty())?;
    let can = world.fitted_weapon_aimed && world.fitted_leap_id.is_some();
    can.then(|| FightMoves { name: duel.strategy_name.clone(), lines: duel.strategy.clone(), reach_m: world.fitted_weapon_range_m })
}

/// Flies a step for the loop. In danger the step only stops the ship, and the loop gets it away and starts the step again.
async fn fly_step(
    client: &mut impl GhostClient,
    step: &Step,
    baseline_hull_damage: f64,
    mut options: RunOptions,
) -> Result<Value> {
    options.limits.indoors = step.is_indoors();
    Box::pin(execute_step(client, step, baseline_hull_damage, &options)).await
}

/// The goals that want the ship now, the most urgent one first.
pub(crate) fn want_ship(goals: &[ActiveGoal], solar_system_id: u64) -> impl Iterator<Item = &ActiveGoal> {
    goals.iter().filter(move |goal| goal.needs_ship() && goal.rests_until(Some(solar_system_id)).is_none())
}

/// How many players may be near the ship, by the step of the first goal that wants it.
pub(crate) fn active_step_parked_ok(goals: &[ActiveGoal], solar_system_id: u64) -> Option<usize> {
    let goal = want_ship(goals, solar_system_id).next()?;
    goal.parked_ok.get(&goal.steps_done()).copied()
}

/// Whether the active step of the first goal wanting the ship explicitly permits acting beside
/// verified stationary non-attacking ships beyond 5 km (`beside_parked: true` on `shield down`
/// or `laid_cast`).
pub(crate) fn active_step_beside_parked(goals: &[ActiveGoal], solar_system_id: u64) -> bool {
    matches!(
        first_step(goals, solar_system_id),
        Some(
            Step::Shield { up: false, beside_parked: Some(true) }
                | Step::LaidCast { beside_parked: Some(true), .. }
        )
    )
}

/// Whether the ship is to rest with its main power off: a mission waits that way, the one that has the ship does not need it
/// for anything else, and no other works the machines or has a step to do beside it. What a mission requires is checked with
/// the power on, and its wait begins after that.
pub(crate) fn wants_power_off(goals: &[ActiveGoal], solar_system_id: u64) -> bool {
    let waits_dark = |goal: &ActiveGoal| {
        goal.requires.is_empty() && current_step(&goal.goal).is_some_and(GoalKind::waits_dark)
    };
    let does_nothing = |goal: &ActiveGoal| match current_step(&goal.goal) {
        None | Some(GoalKind::WaitUntil { .. }) => true,
        Some(GoalKind::CraftOrder { .. } | GoalKind::FinishOrders { .. }) => false,
        // It has to wait for the ship, or for its next round.
        Some(_) => goal.needs_ship(),
    };
    goals.iter().any(waits_dark)
        && want_ship(goals, solar_system_id).next().is_none_or(waits_dark)
        && goals.iter().all(does_nothing)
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

/// The ship that a step spars with, by ball id. The step keeps it under this name in its `progress`, so that the loop
/// goes by it as well, between two tries of the step and in its first look after it.
pub(crate) fn spars_with(progress: &Value) -> Option<String> {
    progress["spars_with"].as_str().map(str::to_owned)
}

/// The ship, by ball id, that a drill broke off from by a line of its moves, by the step's progress.
pub(crate) fn breaks_off_from(progress: &Value) -> Option<String> {
    progress["breaks_off_from"].as_str().filter(|id| !id.is_empty()).map(str::to_owned)
}

/// The ship that the first goal that wants ours spars with, by ball id.
pub(crate) fn partner(goals: &[ActiveGoal], solar_system_id: u64) -> Option<String> {
    match current_step(&want_ship(goals, solar_system_id).next()?.goal)? {
        GoalKind::DelegatedStep { progress, .. } => spars_with(progress),
        _ => None,
    }
}

/// The step of the first goal that wants the ship, unless the loop flies it itself.
pub(crate) fn first_step(goals: &[ActiveGoal], solar_system_id: u64) -> Option<&Step> {
    match current_step(&want_ship(goals, solar_system_id).next()?.goal)? {
        GoalKind::DelegatedStep { step, .. } => Some(step),
        _ => None,
    }
}

/// The player whom `step` is about to engage in a `kite_drill` (character number and whether unarmed).
/// Ordered pilot attacks proceed regardless of local `never_attack` or `duel_policy`, which are advisory only.
pub(crate) fn pilot_target_for(step: &Step, _options: &RunOptions) -> Option<(u64, bool)> {
    let Step::KiteDrill { pilot: Some(pilot_id), unarmed, .. } = step else {
        return None;
    };
    Some((*pilot_id, *unarmed == Some(true)))
}

/// Whether `goal` is currently executing or approaching an armed player attack (`kite_drill` with `pilot` or
/// `hunt_players`, not `unarmed`).
pub(crate) fn is_armed_player_fight(goal: &GoalKind) -> bool {
    let is_armed_drill = |step: &Step| {
        matches!(
            step,
            Step::KiteDrill { pilot: Some(_), unarmed, .. }
                | Step::KiteDrill { hunt_players: Some(true), unarmed, .. }
                if *unarmed != Some(true)
        )
    };
    match goal {
        GoalKind::DelegatedStep { step, .. } => is_armed_drill(step),
        GoalKind::Sequence { steps, cursor } => {
            if let Some(cur) = steps.get(*cursor)
                && is_armed_player_fight(cur)
            {
                return true;
            }
            steps
                .get(*cursor + 1..)
                .into_iter()
                .flatten()
                .any(is_armed_player_fight)
        }
        _ => false,
    }
}

/// Whether the step of the first goal that wants the ship keeps it inside a structure.
pub(crate) fn is_indoors(goals: &[ActiveGoal], solar_system_id: u64) -> bool {
    first_step(goals, solar_system_id).is_some_and(Step::is_indoors)
}

/// Whether that step does not begin beside raiders who could kill the ship.
pub(crate) fn flees_raiders(goals: &[ActiveGoal], solar_system_id: u64) -> bool {
    matches!(
        first_step(goals, solar_system_id),
        Some(
            Step::Acquire { .. }
            | Step::Harvest { .. }
                | Step::Extract { .. }
                | Step::TakeNearby { .. }
                | Step::LootNearby { .. }
                | Step::CanPut { .. }
                | Step::CanTake { .. },
        )
    )
}

/// Whether not even the hits of raiders are a reason to leave by themselves: for every step except a spar, a drill
/// that breaks off when its targets lock the ship, and what comes after such a drill.
pub(crate) fn stands_raiders(goal: &GoalKind) -> bool {
    !flees_locks(goal) && !is_sparring(goal)
}

/// Whether already a lock by raiders is a reason to leave: for a goal that is at a drill that breaks off when its targets
/// lock the ship, or past it.
pub(crate) fn flees_locks(goal: &GoalKind) -> bool {
    !is_at_a_round(goal) && drill_breaks_off_at_a_lock(goal) == Some(true)
}

fn is_sparring(goal: &GoalKind) -> bool {
    matches!(
        current_step(goal),
        Some(GoalKind::DelegatedStep { step, .. })
            if matches!(**step, Step::Weave { .. } | Step::KiteDrill { spar: Some(_), .. })
    )
}

fn is_at_a_round(goal: &GoalKind) -> bool {
    matches!(current_step(goal), Some(GoalKind::DelegatedStep { step, .. }) if matches!(**step, Step::WreckRound { .. }))
}

/// Whether the last drill up to where a goal is breaks off when its targets lock the ship. `None` before its first.
fn drill_breaks_off_at_a_lock(goal: &GoalKind) -> Option<bool> {
    let flown = match goal {
        GoalKind::Sequence { steps, cursor } => &steps[..steps.len().min(cursor + 1)],
        step => std::slice::from_ref(step),
    };
    flown.iter().rev().find_map(|step| match step {
        GoalKind::DelegatedStep { step, .. } => match **step {
            Step::KiteDrill { ship: Some(_), .. } => None,
            Step::KiteDrill { break_on_lock, .. } => Some(break_on_lock == Some(true)),
            _ => None,
        },
        _ => None,
    })
}

/// Whether a goal has a drill still to fly, for which the ship needs its guns. Excludes unarmed drills and player-pilot
/// drills (whose guns stay off until preflight passes).
pub(crate) fn flies_drill(goal: &GoalKind) -> bool {
    match goal {
        GoalKind::Sequence { steps, cursor } => steps.iter().skip(*cursor).any(flies_drill),
        GoalKind::DelegatedStep { step, completed, .. } => {
            !completed
                && matches!(
                    **step,
                    Step::KiteDrill { unarmed, pilot, hunt_players, ref ship, .. }
                        if unarmed != Some(true)
                            && pilot.is_none()
                            && hunt_players != Some(true)
                            && ship.is_none()
                )
        }
        _ => false,
    }
}

/// Whether the step that a goal is at takes the ship on from wherever an escape has left it.
pub(crate) fn flies_on(goal: &GoalKind) -> bool {
    let stays = |step: &GoalKind| {
        matches!(step, GoalKind::CraftOrder { .. } | GoalKind::FinishOrders { .. } | GoalKind::WaitUntil { .. })
    };
    current_step(goal).is_some_and(|step| !stays(step))
}

pub(crate) fn goal_contains_craft(kind: &GoalKind) -> bool {
    match kind {
        GoalKind::CraftOrder { .. } | GoalKind::FinishOrders { .. } => true,
        GoalKind::Sequence { steps, .. } => steps.iter().any(goal_contains_craft),
        _ => false,
    }
}

/// The craft order that a goal is working on now, if any.
fn craft_order(goal: &mut ActiveGoal) -> Option<&mut GoalKind> {
    current_step_mut(&mut goal.goal).filter(|step| matches!(step, GoalKind::CraftOrder { .. }))
}

/// Books a round that is over and comes back. It ended with what it found, or early because of an error. From one that
/// ended early the ship comes home first, and that is booked in the same way. Returns whether the goal is such a round.
pub(crate) fn book_round(
    state: &mut ArbiterState,
    goal_id: &str,
    end: Result<&Value, &str>,
    started_ms: u64,
    solar_system_id: u64,
    options: &RunOptions,
) -> bool {
    state.note_exchange(solar_system_id, options);
    let clock = state.wreck_clock.as_ref().filter(|clock| clock.solar_system_id == solar_system_id);
    let by_clock = clock.and_then(|clock| clock.next_for(started_ms, now_ms()));
    let goal = state.goals.iter_mut().find(|goal| goal.id == goal_id && goal.repeats());
    let step = goal.and_then(|goal| current_step_mut(&mut goal.goal));
    let Some(GoalKind::DelegatedStep { step, next, progress, .. }) = step else { return false };
    let so_far = found_by_then(progress.take());
    let mut last = next.take();
    let ended_early = last.as_mut().and_then(|last| last.ended_early.take());
    let was_way_home = ended_early.is_some();
    let mut found = ended_early.or(end.ok().cloned()).unwrap_or(so_far);
    let mut after = match last {
        Some(booked) if was_way_home => booked,
        last => NextRound::after(&found, started_ms, solar_system_id, last, by_clock),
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

/// Lets a wreck round that cannot go on where it is do so at its next lookout. Returns whether there is one.
pub(crate) fn leave_lookout(goals: &mut [ActiveGoal], goal_id: &str, why: &str, options: &RunOptions) -> bool {
    let goal = goals.iter_mut().find(|goal| goal.id == goal_id);
    let step = goal.and_then(|goal| current_step_mut(&mut goal.goal));
    let Some(GoalKind::DelegatedStep { step, progress, .. }) = step else { return false };
    let Step::WreckRound { lookouts, .. } = &**step else { return false };
    let Some(name) = wreck::leave_lookout(progress, lookouts.as_deref(), why) else { return false };
    options.log_decision("lookout_left", json!({"goal_id": goal_id, "lookout": name, "reason": why}));
    true
}

/// The stack file, and what it said when the goals were last set by it.
#[derive(Default)]
pub(crate) struct StackWatch {
    pub path: Option<PathBuf>,
    /// What a mission has to pass to be flown. Without it, it only has to declare what its steps need.
    pub vet: Option<fn(&StackedMission, &RunOptions) -> Result<()>>,
    taken_up: Option<String>,
    /// Whether a goal was left as it was then, because a step of it was under way.
    is_partial: bool,
}

/// Content fingerprint of `stack.toml` together with every mission file it references, so editing
/// a mission file in place under the same id and path triggers a reload even when `stack.toml`
/// itself is byte-for-byte unchanged.
fn stack_fingerprint(path: &Path) -> Option<String> {
    use sha2::{Digest, Sha256};

    let raw = std::fs::read_to_string(path).ok()?;
    let mut hasher = Sha256::new();
    hasher.update((raw.len() as u64).to_le_bytes());
    hasher.update(raw.as_bytes());
    if let Ok(sf) = toml::from_str::<crate::stack::StackFile>(&raw) {
        for entry in &sf.missions {
            let mpath = entry.file(path);
            let pstr = mpath.to_string_lossy();
            hasher.update((pstr.len() as u64).to_le_bytes());
            hasher.update(pstr.as_bytes());
            match std::fs::read(&mpath) {
                Ok(bytes) => {
                    hasher.update([1u8]);
                    hasher.update((bytes.len() as u64).to_le_bytes());
                    hasher.update(&bytes);
                }
                Err(_) => hasher.update([0u8]),
            }
        }
    }
    Some(format!("{:x}", hasher.finalize()))
}

impl StackWatch {
    pub(crate) fn new(path: PathBuf) -> Self {
        Self { path: Some(path), ..Self::default() }
    }

    /// Sets the goals by the stack file when it has changed: those that are gone from it or whose mission is another
    /// one now go, the new ones come, and all have the file's priorities. A finished mission stays finished for as long
    /// as the file lists it, and one that may not be flown is given up at once. The goal `flying` has a step under way,
    /// which ends before the mission changes. Returns what has changed.
    pub(crate) fn follow(
        &mut self,
        state: &mut ArbiterState,
        failures: &mut HashMap<String, GoalFailure>,
        status: &mut DaemonStatus,
        flying: Option<&str>,
        options: &RunOptions,
    ) -> Vec<HotReloadEvent> {
        let mut changes = Vec::new();
        let Some(path) = &self.path else { return changes };
        let Some(fingerprint) = stack_fingerprint(path) else { return changes };
        let is_known = self.taken_up.as_ref() == Some(&fingerprint);
        if is_known && (flying.is_some() || !self.is_partial) {
            return changes;
        }
        (self.taken_up, self.is_partial) = (Some(fingerprint), flying.is_some());
        let mut note = |kind: &str, id: &str, priority: Option<u32>, detail: String| {
            // The second look at the same file is for the goal that had a step under way.
            if kind != "rejected" || !is_known {
                changes.push(HotReloadEvent { kind: kind.into(), mission_id: id.to_owned(), priority, detail });
            }
        };
        let tell = |what: &str, payload: Value| {
            if let Some(sink) = &options.log {
                sink.write("decision", what, payload);
            }
        };
        let (loaded, older) = match load_stack_beside_older(path) {
            Ok(loaded) => loaded,
            Err(err) => {
                status.last_event = Some(format!("stack_reload_error: {err:#}"));
                tell("stack_error", json!({"path": path, "error": format!("{err:#}")}));
                note("rejected", "<stack.toml>", None, format!("{err:#}"));
                return changes;
            }
        };
        // One from before the `flight` goes on if it is under way and stays ended if it has ended, but does not start.
        let is_older = |key: &String| key.rsplit_once(':').is_some_and(|(id, _)| older.contains_key(id));
        for (id, why) in &older {
            let is_it = |key: &String| key.rsplit_once(':').is_some_and(|(of, _)| of == id);
            let has_ended = state.completed_missions.iter().chain(state.failed_missions.keys()).any(is_it);
            if !has_ended && !state.goals.iter().any(|goal| goal.id == *id) {
                status.last_event = Some(format!("goal_failed: {id}: {why:#}"));
                tell("goal_failed", json!({"goal_id": id, "reason": "old_step", "error": format!("{why:#}")}));
                note("rejected", id, None, format!("{why:#}"));
            }
        }
        let listed: HashMap<String, String> =
            loaded.iter().filter_map(|sm| Some((sm.id.clone(), mission_sha256(&sm.mission).ok()?))).collect();
        let vet = self.vet.unwrap_or(|_, _| Ok(()));
        let refused = |sm: &StackedMission| Some((sm.id.clone(), format!("{:#}", vet(sm, options).err()?)));
        let refused: HashMap<String, String> =
            loaded.iter().filter(|sm| flying != Some(&sm.id)).filter_map(refused).collect();
        let before = state.clone();
        state.goals.retain(|goal| {
            let sha = listed.get(&goal.id);
            let stays = goal.id == "bingo-home"
                || goal.order_id.is_some()
                || flying == Some(&goal.id)
                || older.contains_key(&goal.id);
            if stays || (sha.is_some() && sha == goal.mission_sha256.as_ref()) {
                return !refused.contains_key(&goal.id);
            }
            let reason = if sha.is_some() { "mission changed in stack manifest" } else { "removed from stack manifest" };
            status.last_event = Some(format!("goal_removed: {}", goal.id));
            tell("goal_removed", json!({"goal_id": goal.id, "reason": reason}));
            note("removed", &goal.id, None, reason.into());
            if let (Some(sha), Some(next)) = (&goal.mission_sha256, goal.next_round()) {
                state.next_rounds.insert(sha.clone(), next.clone());
            }
            false
        });
        state.next_rounds.retain(|_, next| next.due_ms > now_ms());
        failures.retain(|id, _| state.goals.iter().any(|goal| goal.id == *id));
        // A mission that leaves the file and comes back runs again.
        let is_listed = |key: &String| is_older(key) || listed.iter().any(|(id, sha)| *key == format!("{id}:{sha}"));
        state.completed_missions.retain(is_listed);
        state.failed_missions.retain(|key, _| is_listed(key));
        for sm in loaded {
            let Some(sha) = listed.get(&sm.id) else { continue };
            let key = format!("{}:{sha}", sm.id);
            if state.completed_missions.contains(&key) {
                status.last_event = Some(format!("stack_skipped_completed: {}", sm.id));
                tell("stack_skipped", json!({"goal_id": sm.id, "reason": "already_completed", "key": key}));
            } else if let Some(why) = state.failed_missions.get(&key) {
                status.last_event = Some(format!("stack_skipped_failed: {}", sm.id));
                tell("stack_skipped", json!({"goal_id": sm.id, "reason": "previously_failed", "error": why, "key": key}));
            } else if let Some(why) = refused.get(&sm.id) {
                status.last_event = Some(format!("goal_failed: {}: {why}", sm.id));
                tell(
                    "goal_failed",
                    json!({
                        "goal_id": sm.id,
                        "reason": crate::script_ipc::classify_reason(why),
                        "error": why,
                    }),
                );
                note("rejected", &sm.id, Some(sm.priority), why.clone());
                state.failed_missions.insert(key, truncate_failure_reason(why));
            } else if let Some(goal) = state.goals.iter_mut().find(|goal| goal.id == sm.id) {
                goal.priority = goal_priority(sm.priority);
                goal.when_attacked = sm.mission.when_attacked;
                goal.max_death_chance = sm.mission.max_death_chance;
                goal.raider_outlook_s = sm.mission.raider_outlook_s;
                goal.loot_kills = sm.mission.loot_kills;
                goal.max_gear_loss_chance = sm.mission.max_gear_loss_chance;
                goal.avoid_zones = sm.mission.avoid_zones.clone();
                goal.override_escape = sm.mission.override_escape;
                goal.shield_on_failure = sm.mission.shield_on_failure;
                goal.fuel_reserve_kg = sm.mission.fuel_reserve_kg;
                goal.return_casts = sm.mission.return_casts;
                goal.max_shell_injuries = sm.mission.max_shell_injuries;
                goal.max_online_leaps = sm.mission.max_online_leaps;
                goal.on_stranger = sm.mission.on_stranger.clone();
                goal.on_escape = sm.mission.on_escape.clone();
                goal.allow_attack_player = !is_copilot_mission_source(sm.source.as_deref())
                    || sm.mission
                        .needed_rights_for_overlay(&options.overlay)
                        .contains(&crate::step::Right::AttackPlayer);
                if goal.when_attacked.is_some()
                    || goal.max_death_chance.is_some()
                    || goal.raider_outlook_s.is_some()
                    || goal.max_gear_loss_chance.is_some()
                    || goal.override_escape
                    || goal.on_stranger.is_some()
                    || goal.on_escape.is_some()
                {
                    goal.background = false;
                }
            } else {
                if let Some(mut goal) = stacked_goal(&sm, sha, &options.overlay) {
                    if !goal.background {
                        let is_copilot = is_copilot_mission_source(sm.source.as_deref());
                        if is_copilot {
                            state.evict_script_claim(
                                "owner_stopped",
                                "another mission was added to the stack",
                            );
                        } else {
                            state.set_owner_held("owner added a foreground mission to the stack");
                        }
                    }
                    if options.log.is_some() {
                        goal.execution_id = Some(crate::telemetry::unique_id());
                    }
                    state.goals.push(goal);
                }
                note("added", &sm.id, Some(sm.priority), format!("{} step(s)", sm.mission.steps.len()));
            }
        }
        if *state != before {
            state.goals.sort_by_key(|goal| goal.priority);
            let _ = state.save();
        }
        changes
    }
    /// Computes the effective goal list if `stack.toml` has changed since the last `reload()`
    /// without mutating `state.goals`. Returns `None` when `stack.toml` is unchanged or absent.
    pub(crate) fn peek_goals(&self, state: &ArbiterState, options: &RunOptions) -> Option<Vec<ActiveGoal>> {
        let path = self.path.as_ref()?;
        let fingerprint = stack_fingerprint(path)?;
        if self.taken_up.as_ref() == Some(&fingerprint) {
            return None;
        }
        let (loaded, older) = load_stack_beside_older(path).ok()?;
        let listed: HashMap<String, String> = loaded
            .iter()
            .filter_map(|sm| Some((sm.id.clone(), mission_sha256(&sm.mission).ok()?)))
            .collect();
        let vet = self.vet.unwrap_or(|_, _| Ok(()));
        let refused: HashSet<String> = loaded
            .iter()
            .filter(|sm| vet(sm, options).is_err())
            .map(|sm| sm.id.clone())
            .collect();
        let mut goals = state.goals.clone();
        goals.retain(|goal| {
            if goal.id == "bingo-home" || goal.order_id.is_some() || older.contains_key(&goal.id) {
                return true;
            }
            let sha = listed.get(&goal.id);
            sha.is_some() && sha == goal.mission_sha256.as_ref() && !refused.contains(&goal.id)
        });
        for sm in loaded {
            let Some(sha) = listed.get(&sm.id) else { continue };
            let key = format!("{}:{sha}", sm.id);
            if state.completed_missions.contains(&key)
                || state.failed_missions.contains_key(&key)
                || refused.contains(&sm.id)
            {
                continue;
            }
            if let Some(goal) = goals.iter_mut().find(|goal| goal.id == sm.id) {
                goal.priority = goal_priority(sm.priority);
                goal.when_attacked = sm.mission.when_attacked;
                goal.max_death_chance = sm.mission.max_death_chance;
                goal.raider_outlook_s = sm.mission.raider_outlook_s;
                goal.loot_kills = sm.mission.loot_kills;
                goal.max_gear_loss_chance = sm.mission.max_gear_loss_chance;
                goal.avoid_zones = sm.mission.avoid_zones.clone();
                goal.override_escape = sm.mission.override_escape;
                goal.shield_on_failure = sm.mission.shield_on_failure;
                goal.fuel_reserve_kg = sm.mission.fuel_reserve_kg;
                goal.return_casts = sm.mission.return_casts;
                goal.max_shell_injuries = sm.mission.max_shell_injuries;
                goal.max_online_leaps = sm.mission.max_online_leaps;
                goal.on_stranger = sm.mission.on_stranger.clone();
                goal.on_escape = sm.mission.on_escape.clone();
                goal.allow_attack_player = !is_copilot_mission_source(sm.source.as_deref())
                    || sm.mission
                        .needed_rights_for_overlay(&options.overlay)
                        .contains(&crate::step::Right::AttackPlayer);
                if goal.when_attacked.is_some()
                    || goal.max_death_chance.is_some()
                    || goal.raider_outlook_s.is_some()
                    || goal.max_gear_loss_chance.is_some()
                    || goal.override_escape
                    || goal.on_stranger.is_some()
                    || goal.on_escape.is_some()
                {
                    goal.background = false;
                }
            } else {
                goals.extend(stacked_goal(&sm, sha, &options.overlay));
            }
        }
        goals.sort_by_key(|goal| goal.priority);
        Some(goals)
    }

    /// The pilot target of the highest-priority mission waiting in the stack file when the file has not yet been taken up
    /// into `state.goals`. Used before a tick's first live look so a newly queued pilot drill's target is known without
    /// altering tick-1 `state.goals` for other missions.
    pub(crate) fn peek_pilot_target(
        &self,
        state: &ArbiterState,
        solar_system_id: u64,
        options: &RunOptions,
    ) -> Option<(u64, bool)> {
        let goals = self.peek_goals(state, options)?;
        first_step(&goals, solar_system_id).and_then(|step| pilot_target_for(step, options))
    }
}

/// Summarizes completed `CraftOrder` steps in `goal` into `(text, detail)` for `OrderOutcome` and
/// `mission_done`, reporting requested runs vs actual runs made and whether stock trimmed the job.
pub(crate) fn craft_outcome_summary(goal: &ActiveGoal) -> (String, Option<Value>) {
    let mut crafts: Vec<Value> = Vec::new();
    let mut total_requested: u32 = 0;
    let mut total_made: u32 = 0;
    let mut any_clipped = false;
    let mut any_left_running = false;
    let mut single_recipe: Option<u64> = None;

    for step in goal.steps() {
        if let GoalKind::CraftOrder {
            recipe_id,
            runs,
            requested_runs,
            target_batches,
            completed_batches,
            runs_made,
            clipped_to_stock,
            leave,
            ..
        } = step
        {
            let per_batch = if *requested_runs > 0 { *requested_runs } else { *runs };
            let req = per_batch.saturating_mul((*target_batches).max(1));
            let made = if *runs_made > 0 || *clipped_to_stock {
                *runs_made
            } else if *completed_batches >= *target_batches {
                req
            } else {
                0
            };
            let trimmed = *clipped_to_stock || made < req;
            total_requested = total_requested.saturating_add(req);
            total_made = total_made.saturating_add(made);
            any_clipped |= trimmed;
            any_left_running |= *leave;
            single_recipe = if crafts.is_empty() { Some(*recipe_id) } else { None };
            let mut item = json!({
                "recipe_id": recipe_id,
                "requested_runs": req,
                "runs": made,
                "clipped_to_stock": trimmed,
            });
            if *leave {
                item["left_running"] = json!(true);
            }
            crafts.push(item);
        }
    }
    if crafts.is_empty() {
        return (String::new(), None);
    }
    let mut detail = serde_json::Map::new();
    if let Some(rid) = single_recipe {
        detail.insert("recipe_id".into(), json!(rid));
    }
    detail.insert("requested_runs".into(), json!(total_requested));
    detail.insert("runs".into(), json!(total_made));
    detail.insert("clipped_to_stock".into(), json!(any_clipped));
    if any_left_running {
        detail.insert("left_running".into(), json!(true));
    }
    detail.insert("crafts".into(), Value::Array(crafts));
    let text = if any_clipped {
        format!("craft trimmed to stock: {total_made} of {total_requested} runs")
    } else {
        String::new()
    };
    (text, Some(Value::Object(detail)))
}

/// Returns `true` when `goal` finished with a trailing `Step::Shield { up: true }` handed off to
/// daemon pending `raise_shield` because the shield was still on cooldown.
pub(crate) fn shield_pending_raise(goal: &ActiveGoal) -> bool {
    matches!(
        goal.steps().last(),
        Some(GoalKind::DelegatedStep { step, progress, .. })
            if matches!(**step, Step::Shield { up: true, .. })
                && progress["shield_pending_raise"] == true
    )
}

/// Whether a step may lower the Displacement Shield, or takes the pilot elsewhere.
pub(crate) fn leaves_shield(step: &Step) -> bool {
    match step {
        Step::Shield { up, .. } => !*up,
        Step::BoardShip { .. }
        | Step::Flight(_)
        | Step::Cast { .. }
        | Step::LaidCast { .. }
        | Step::DuoCast { .. }
        | Step::StaticCast { .. }
        | Step::Jump { .. } => true,
        Step::Call { command, .. } => command == "deactivate_module",
        _ => false,
    }
}

/// Whether the mission has to leave the ship behind its raised Displacement Shield: its last `shield` step raises it, and
/// neither a later step nor another order has [left it](leaves_shield) since. A raise that was handed off to the daemon
/// does not count.
pub(crate) fn ends_behind_shield(goal: &ActiveGoal) -> bool {
    for kind in goal.steps().iter().rev() {
        let GoalKind::DelegatedStep { step, progress, .. } = kind else { continue };
        if leaves_shield(step) {
            return false;
        }
        if matches!(**step, Step::Shield { .. }) {
            return progress["left_since"] != true && !shield_pending_raise(goal);
        }
    }
    false
}

/// Books an order that has [left the shield](leaves_shield): the missions that have raised it by now no longer have to end
/// behind it.
pub(crate) fn note_shield_left(goals: &mut [ActiveGoal]) {
    for goal in goals {
        let steps = match &mut goal.goal {
            GoalKind::Sequence { steps, .. } => steps.as_mut_slice(),
            only => std::slice::from_mut(only),
        };
        let raised = steps.iter_mut().rev().find_map(|kind| match kind {
            GoalKind::DelegatedStep { step, completed: true, progress, .. }
                if matches!(**step, Step::Shield { up: true, .. }) =>
            {
                Some(progress)
            }
            _ => None,
        });
        if let Some(progress) = raised {
            progress["left_since"] = json!(true);
        }
    }
}

/// Whether the last step of the mission is one that [`raise_again`] has added.
pub(crate) fn raises_again(goal: &ActiveGoal) -> bool {
    matches!(
        goal.steps().last(),
        Some(GoalKind::DelegatedStep { progress, .. }) if progress["raises_again"] == true
    )
}

/// Adds a step to the mission that raises the shield again, which has gone down without an order.
pub(crate) fn raise_again(goal: &mut ActiveGoal) {
    let mut again = lift(&Step::Shield { up: true, beside_parked: None });
    if let GoalKind::DelegatedStep { progress, .. } = &mut again {
        *progress = json!({"raises_again": true});
    }
    match &mut goal.goal {
        GoalKind::Sequence { steps, .. } => steps.push(again),
        only => *only = GoalKind::Sequence { steps: vec![only.clone(), again], cursor: 0 },
    }
}

/// Takes a finished goal off the list and remembers its mission, so that the stack file does not bring it back.
/// Returns what the hooks are told.
pub(crate) fn retire(state: &mut ArbiterState, idx: usize, status: &mut DaemonStatus, options: &RunOptions) -> Value {
    let done = state.goals.remove(idx);
    status.stack_runs += 1;
    status.last_event = Some(format!("goal_done: {}", done.id));
    let mut done_log = json!({"goal_id": done.id});
    if let (_, Some(detail)) = craft_outcome_summary(&done)
        && let (Some(dst), Some(src)) = (done_log.as_object_mut(), detail.as_object())
    {
        for key in ["recipe_id", "requested_runs", "runs", "clipped_to_stock", "left_running"] {
            if let Some(val) = src.get(key) {
                dst.insert(key.to_owned(), val.clone());
            }
        }
    }
    if shield_pending_raise(&done)
        && let Some(dst) = done_log.as_object_mut()
    {
        dst.insert("shield_pending_raise".to_owned(), json!(true));
    }
    options.log_decision("mission_done", done_log);
    let told = json!({"goal_id": done.id, "priority": done.priority});
    state.remember(done);
    told
}

/// Books a job that was started, or whose output was collected, by what the game has answered. The batch counts for the
/// goal that started it, whoever collects it.
/// Effective `drop` goods active for background Debris refining (`P1:refine`), combining overlay
/// and active `wreck_round` / `loot_nearby` steps while respecting explicit overlay and step `[keep]`.
fn active_drop_for_refine(state: &ArbiterState, options: &RunOptions) -> DropGoods {
    if !state.goals.iter().any(ActiveGoal::throws_out) {
        return DropGoods::default();
    }
    let mut drop = options.overlay.drop.clone();
    let mut keep = options.overlay.keep.clone();
    for goal in &state.goals {
        for step in goal.steps().iter().skip(goal.steps_done()) {
            if let GoalKind::DelegatedStep { step, .. } = step {
                match &**step {
                    Step::WreckRound { keep: step_keep, drop: step_drop, .. }
                    | Step::LootNearby { keep: step_keep, drop: step_drop, .. } => {
                        keep.add(step_keep);
                        drop.add(step_drop);
                    }
                    _ => {}
                }
            }
        }
    }
    effective_drop(&drop, &keep)
}

pub(crate) fn book_craft(
    state: &mut ArbiterState,
    slots: &mut HashMap<String, IndustrySlot>,
    order: &CommandProposal,
    found: &Value,
    options: &RunOptions,
) {
    let goal_id = &order.goal_id;
    let module_of = |key: &str| find_slot(slots, key).map(|slot| slot.module_id.clone());
    let (module, now_is, now_recipe, what, told) = match &order.command {
        ShipCommand::StartCraft { machine_key, recipe_id, runs, .. } => {
            state.active_jobs.insert(machine_key.clone(), *recipe_id);
            state.active_job_owners.insert(machine_key.clone(), goal_id.clone());
            if goal_id == crate::refine::REFINING {
                state.pending_refine_drop = active_drop_for_refine(state, options);
            }
            let started = found["runs"].as_f64().map_or(*runs, |started| started as u32);
            let clipped_to_stock = found["clipped_to_stock"] == true;
            let reported_cap = found["facility_cap"]
                .as_u64()
                .and_then(|c| u32::try_from(c).ok())
                .filter(|&c| c > 0);
            let goal = state.goals.iter_mut().find(|goal| goal.id == *goal_id);
            let mut left_running = false;
            if let Some(GoalKind::CraftOrder {
                runs: step_runs,
                requested_runs,
                target_batches,
                completed_batches,
                batch_started,
                rest,
                runs_made,
                clipped_to_stock: step_clipped,
                leave,
                facility_cap,
                active_slot_key,
                ..
            }) = goal.and_then(craft_order)
            {
                if let Some(cap) = reported_cap {
                    *facility_cap = Some(cap);
                }
                *active_slot_key = Some(machine_key.clone());
                let remaining = if clipped_to_stock {
                    0
                } else {
                    (*step_runs).saturating_sub(started)
                };
                (*batch_started, *rest) = (true, remaining);
                *runs_made = runs_made.saturating_add(started);
                *step_clipped |= clipped_to_stock;
                if *leave {
                    let req = if *requested_runs > 0 { *requested_runs } else { *step_runs }
                        .saturating_mul((*target_batches).max(1));
                    if *runs_made >= req && !*step_clipped && *rest == 0 {
                        *completed_batches = *target_batches;
                        left_running = true;
                    }
                }
            }
            if left_running {
                state.active_jobs.remove(machine_key);
                state.active_job_owners.remove(machine_key);
            }
            let mut told = if clipped_to_stock {
                json!({
                    "goal_id": goal_id,
                    "machine": machine_key,
                    "recipe_id": recipe_id,
                    "runs": started,
                    "requested_runs": runs,
                    "clipped_to_stock": true,
                })
            } else {
                json!({"goal_id": goal_id, "machine": machine_key, "recipe_id": recipe_id, "runs": started})
            };
            if left_running {
                told["left_running"] = json!(true);
            }
            (module_of(machine_key), IndustryJobState::Running, Some(*recipe_id), "craft_started", told)
        }
        ShipCommand::CollectCraft { machine_key, recipe_id, .. } => {
            let left_ready = found["left_in_machine"] == true || found["deliver_only"] == true;
            state.active_jobs.remove(machine_key);
            state.active_job_owners.remove(machine_key);
            if goal_id == crate::refine::REFINING {
                let mut drop = active_drop_for_refine(state, options);
                drop.add(&state.pending_refine_drop);
                state.pending_refine_drop.clear();
                let drop = effective_drop(&drop, &options.overlay.keep);
                if !drop.is_empty() {
                    state.drop_after_refine.add(&drop);
                }
            }
            let module = module_of(machine_key);
            for wanted in state.goals.iter_mut().filter_map(craft_order) {
                if let GoalKind::CraftOrder {
                    machine_key: order_key,
                    active_slot_key,
                    recipe_id: made,
                    batch_started: true,
                    ..
                } = &*wanted
                    && made == recipe_id
                    && module_of(active_slot_key.as_deref().unwrap_or(order_key.as_str())) == module
                {
                    count_batch(wanted);
                    break;
                }
            }
            let told = json!({"goal_id": goal_id, "machine": machine_key, "recipe_id": recipe_id});
            let (now_is, now_recipe) = if left_ready {
                (IndustryJobState::Ready, Some(*recipe_id))
            } else {
                (IndustryJobState::Idle, None)
            };
            (module, now_is, now_recipe, "crafted", told)
        }
        _ => return,
    };
    for slot in slots.values_mut().filter(|slot| Some(&slot.module_id) == module.as_ref()) {
        slot.state = now_is.clone();
        slot.recipe_id = now_recipe;
        slot.started_by_you = true;
        if now_is == IndustryJobState::Idle {
            slot.job_product = None;
        }
    }
    if let Some(sink) = &options.log {
        sink.write("decision", what, told);
    }
}

/// If `goal_id` is currently executing `GoalKind::FinishOrders` without `jettison_uncollectable`
/// and `error` reports an oversized finished output (`CRAFT_OUTPUT_TOO_LARGE_PREFIX`), records
/// `machine_key` in `skipped_machines` so `finish_orders` can skip that machine, log a warning,
/// and collect the remaining ready machines instead of failing the entire step.
pub(crate) fn skip_oversized_finish_orders(
    state: &mut ArbiterState,
    slots: &HashMap<String, IndustrySlot>,
    goal_id: &str,
    machine_key: &str,
    error: &str,
    options: &RunOptions,
) -> bool {
    if !error.contains(crate::exec::craft::CRAFT_OUTPUT_TOO_LARGE_PREFIX) {
        return false;
    }
    let Some(goal) = state.goals.iter_mut().find(|g| g.id == goal_id) else {
        return false;
    };
    let Some(GoalKind::FinishOrders {
        jettison_uncollectable: false,
        skipped_machines,
        ..
    }) = current_step_mut(&mut goal.goal)
    else {
        return false;
    };
    let canonical = find_slot(slots, machine_key)
        .map(|s| s.module_id.to_string())
        .unwrap_or_else(|| machine_key.to_owned());
    if !skipped_machines.iter().any(|k| k == &canonical) {
        skipped_machines.push(canonical);
    }
    if !skipped_machines.iter().any(|k| k == machine_key) {
        skipped_machines.push(machine_key.to_owned());
    }
    options.log_decision(
        "finish_orders_skipped_oversized",
        json!({
            "goal_id": goal_id,
            "machine": machine_key,
            "error": error,
        }),
    );
    options.say(&format!(
        "{goal_id}: skipped oversized finished job on {machine_key} (use install with from_module or finish_orders with jettison_uncollectable: true to clear it): {error}"
    ));
    true
}

/// Logs once per machine any active (Ready or Running) job started by another character that any
/// `FinishOrders` step entered or completed during the tick (`previous..=after`) is skipping.
pub(crate) fn log_other_character_finish_orders(
    goal: &mut ActiveGoal,
    previous: usize,
    world: &ArbiterWorld,
    options: &RunOptions,
) {
    let goal_id = goal.id.clone();
    let mut others: Vec<(&String, &IndustrySlot)> = world
        .industry
        .iter()
        .filter(|(k, s)| k.starts_with("id:") && s.is_other_character_job())
        .collect();
    if others.is_empty() {
        return;
    }
    others.sort_by_key(|(k, _)| *k);

    let log_step = |step: &mut GoalKind| {
        let GoalKind::FinishOrders {
            logged_other_machines,
            ..
        } = step
        else {
            return;
        };
        for (key, slot) in &others {
            let canonical = slot.slot_key();
            if logged_other_machines
                .iter()
                .any(|seen| seen == &canonical || seen == *key)
            {
                continue;
            }
            logged_other_machines.push(canonical.clone());
            let product = slot
                .job_product
                .clone()
                .or_else(|| slot.recipe_id.map(|r| format!("recipe {r}")))
                .unwrap_or_else(|| "unknown product".to_owned());
            let state = match slot.state {
                IndustryJobState::Ready => "ready",
                IndustryJobState::Running => "running",
                IndustryJobState::Idle => continue,
            };
            options.log_decision(
                "finish_orders_skipped_other",
                json!({
                    "goal_id": goal_id,
                    "machine": canonical,
                    "type_name": slot.type_name,
                    "product": product,
                    "recipe_id": slot.recipe_id,
                    "state": state,
                }),
            );
            options.say(&format!(
                "{goal_id}: skipping {state} job on {} ({canonical}) making {product}: started by another character",
                slot.type_name
            ));
        }
    };

    match &mut goal.goal {
        GoalKind::Sequence { steps, cursor } => {
            if !steps.is_empty() {
                let end = (*cursor).min(steps.len() - 1);
                if previous <= end {
                    for step in &mut steps[previous..=end] {
                        log_step(step);
                    }
                }
            }
        }
        other => log_step(other),
    }
}

/// Counts the batch of a craft that is out of its machine, or goes on with the runs that its job could not take.
fn count_batch(craft: &mut GoalKind) {
    if let GoalKind::CraftOrder {
        runs,
        completed_batches,
        batch_started,
        rest,
        active_slot_key,
        ..
    } = craft
    {
        *batch_started = false;
        *active_slot_key = None;
        match *rest {
            0 => *completed_batches = completed_batches.saturating_add(1),
            left => *runs = left,
        }
    }
}

/// Books the jobs that a new look at the machines no longer finds: what they made is aboard, because someone else took
/// it out, or because the answer to the order for it was lost. None of them is started again.
pub(crate) fn book_jobs_gone(
    state: &mut ArbiterState,
    slots: &HashMap<String, IndustrySlot>,
    options: &RunOptions,
) {
    for goal in &mut state.goals {
        let goal_id = goal.id.clone();
        if let Some(craft) = craft_order(goal)
            && let GoalKind::CraftOrder {
                machine_key,
                active_slot_key,
                recipe_id,
                batch_started: true,
                ..
            } = &*craft
        {
            let tracked = active_slot_key.as_deref().unwrap_or(machine_key.as_str());
            if find_slot(slots, tracked).is_some_and(|slot| slot.state == IndustryJobState::Idle) {
                state.active_jobs.remove(tracked);
                state.active_job_owners.remove(tracked);
                state.active_jobs.remove(machine_key);
                state.active_job_owners.remove(machine_key);
                let told = json!({"goal_id": goal_id, "machine": tracked, "recipe_id": recipe_id, "was_gone": true});
                options.log_decision("crafted", told);
                count_batch(craft);
            }
        }
    }
    state.active_jobs.retain(|key, _| {
        find_slot(slots, key).is_none_or(|slot| slot.state != IndustryJobState::Idle)
    });
    state.active_job_owners.retain(|key, _| state.active_jobs.contains_key(key));
}

/// How far the step that a goal is at had come when it was last interrupted.
pub(crate) fn progress_of<'a>(goals: &'a mut [ActiveGoal], goal_id: &str) -> Option<&'a mut Value> {
    let goal = goals.iter_mut().find(|goal| goal.id == goal_id)?;
    match current_step_mut(&mut goal.goal)? {
        GoalKind::DelegatedStep { progress, .. } => Some(progress),
        _ => None,
    }
}

/// Has the harvest or the extract that the ship is at, if it is at one, [go back](BackTo) to this place in this solar
/// system before it goes on. When it has not yet come back from an earlier escape, it goes to where that one began.
pub(crate) fn send_miner_back(goals: &mut [ActiveGoal], (system, place): (u64, Vec3), says: ComeBack) {
    if !matches!(first_step(goals, system), Some(Step::Harvest { .. } | Step::Extract { .. })) {
        return;
    }
    let Some(goal_id) = want_ship(goals, system).next().map(|goal| goal.id.clone()) else { return };
    if let Some(so_far) = progress_of(goals, &goal_id) {
        let back_to = &mut so_far["back_to"];
        let (system, place) = serde_json::from_value::<BackTo>(back_to.clone())
            .map_or((system, place), |earlier| (earlier.system, earlier.place));
        *back_to = json!(BackTo {
            system,
            place,
            wait_s: says.wait_s.unwrap_or(RAIDERS_LEAVE_WITHIN_S),
            clear_m: says.clear_m.unwrap_or(CLEAR_OF_RAIDERS_M),
            max_returns: says.max_returns.unwrap_or(MAX_RETURNS),
        });
    }
}

pub(crate) fn mark_one_shot_goal_completed(goals: &mut [ActiveGoal], goal_id: &str) {
    for goal in goals.iter_mut().filter(|goal| goal.id == goal_id) {
        if let Some(GoalKind::DelegatedStep { completed, .. }) = current_step_mut(&mut goal.goal) {
            *completed = true;
        }
    }
}

/// Marks the current step of `goal_id` completed and drops any remaining steps in its sequence so
/// the mission finishes cleanly after an early return (for example `go_home` triggered by
/// `if_below_kg`).
pub(crate) fn mark_mission_completed(goals: &mut [ActiveGoal], goal_id: &str) {
    for goal in goals.iter_mut().filter(|goal| goal.id == goal_id) {
        match &mut goal.goal {
            GoalKind::Sequence { steps, cursor } => {
                if let Some(GoalKind::DelegatedStep { completed, .. }) = steps.get_mut(*cursor) {
                    *completed = true;
                }
                steps.truncate((*cursor + 1).min(steps.len()));
            }
            GoalKind::DelegatedStep { completed, .. } => *completed = true,
            _ => {}
        }
    }
}


#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::exec::leap_game::PRINTER_ID;
    use gmind_client::MockClient;

    pub(crate) fn temp_dir(tag: &str) -> std::path::PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "gmind_arbiter_{tag}_{}_{}_{}",
            std::process::id(),
            now_ms(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn only_the_most_urgent_goal_moves_the_ship_while_the_others_work_beside_it() {
        use ResourceSlot::{CargoTransfer, CastSlot, HullMotion, Printer, ShipSystem};
        let order = |(priority, goal, resource): (u8, &str, ResourceSlot)| CommandProposal {
            priority,
            goal_id: goal.into(),
            resource,
            command: ShipCommand::Stop,
            reason: String::new(),
        };
        let winners = |orders: Vec<(u8, &str, ResourceSlot)>| -> Vec<String> {
            let won = arbitrate(orders.into_iter().map(order).collect(), &HashSet::new());
            won.into_iter().map(|win| win.goal_id).collect()
        };
        let beside = [(4, "prints", Printer { key: "1".into() }), (4, "salve", ShipSystem)];
        for first in [HullMotion, CastSlot, CargoTransfer] {
            for second in [HullMotion, CastSlot, CargoTransfer] {
                let mut orders = vec![(3, "second", second.clone()), (2, "first", first.clone())];
                orders.extend(beside.clone());
                assert_eq!(winners(orders), ["first", "prints", "salve"], "{first:?} before {second:?}");
            }
        }
        // An escape can fly while it plots its cast.
        assert_eq!(winners(vec![(0, "escape", HullMotion), (0, "escape", CastSlot)]), ["escape", "escape"]);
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
                    exact_runs: false,
                },
                reason: "lower priority craft".into(),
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
                    exact_runs: false,
                },
                reason: "higher priority craft".into(),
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
            },
        ];
        let winners = arbitrate(proposals, &blocked);
        assert_eq!(winners.len(), 1);
        assert_eq!(winners[0].goal_id, "P0:safety");
    }

    #[test]
    fn arbiter_state_round_trips_level_triggered_goals() {
        let dir = temp_dir("state");
        let path = dir.join("daemon_state.json");
        let mut st = ArbiterState::default();
        st.goals.push(ActiveGoal {
            execution_id: None,
            assignment_id: None,
            order_id: None,
            script_id: None,
            id: "salves".into(),
            priority: 2,
            mission_sha256: Some("abc123".into()),
            background: true,
            requires: Requirements::default(),
            parked_ok: BTreeMap::from([(0, 12)]),
            allowed_scopes: Vec::new(),
            when_attacked: None,
            max_death_chance: None, raider_outlook_s: None, loot_kills: None, max_gear_loss_chance: None,
            avoid_zones: Vec::new(),
            override_escape: false,
        shield_on_failure: false,
            fuel_reserve_kg: None,
            return_casts: None,
            max_shell_injuries: None,
            on_stranger: None,
            on_escape: None,
            check_in_every_s: None,
            stuck_after_check_ins: None,
            switch_wait_s: None,
            max_online_leaps: None,
            pending_switch: None,
            allow_attack_player: false,
            cancelling: false,
            was_home: false,
            last_can_ball_id: None,
            merged_section_ids: Vec::new(),
            delivered_section_id: None,
            goal: GoalKind::CraftOrder {
                machine_key: "type:emergency printer".into(),
                recipe_id: 77,
                runs: 2,
                requested_runs: 2,
                keep: vec!["Platinoids".into()],
                target_batches: 3,
                completed_batches: 1,
                batch_started: true,
                rest: 0,
                runs_made: 2,
                clipped_to_stock: false,
                fit: false,
                leave: false,
                facility_cap: None,
                active_slot_key: None,
                in_flight: false,
                recovered_in_flight: false,
            },
        });
        st.completed_missions.insert("done".into());
        st.file = Some(path.clone());
        st.save().unwrap();

        let loaded = ArbiterState::load(&path).unwrap();
        assert_eq!(loaded.goals.len(), 1);
        assert_eq!(loaded.completed_missions, st.completed_missions);
        let _ = std::fs::remove_dir_all(&dir);
    }

    pub(crate) fn goal_of(steps: &str) -> ActiveGoal {
        mission_to_active_goal("mission", 1, "sha123", &crate::step::parse_mission_str(steps).unwrap()).unwrap()
    }

    #[test]
    fn the_loop_waits_and_works_the_machines_and_leaves_every_other_step_to_the_runner() {
        let beside = r#"{"do": "recharge", "to": 200}, {"do": "wait", "seconds": 5}, {"do": "craft", "recipe_id": 1},
            {"do": "finish_orders"}, {"do": "use", "type": "Thermal Salve"}, {"do": "refuel", "to_kg": 400}"#;
        let is_own = |goal: &ActiveGoal| {
            let GoalKind::Sequence { steps, .. } = &goal.goal else { panic!("{goal:?}") };
            steps.iter().map(|step| !matches!(step, GoalKind::DelegatedStep { .. })).collect::<Vec<_>>()
        };
        let goal = goal_of(&format!("[{beside}]"));
        assert!(goal.background);
        assert_eq!(is_own(&goal), [true, true, true, true, false, false]);
        for more in [
            r#"{"do": "undock"}"#,
            r#"{"do": "flight", "to": "point", "point": [1000, 0, 0]}"#,
            r#"{"do": "jump", "gate_to": "SYS-B"}"#,
            r#"{"do": "harvest", "kind": "Grist", "stock": 100, "yields": {"Grist Ore": 10}}"#,
        ] {
            let goal = goal_of(&format!("[{beside}, {more}]"));
            assert_eq!((goal.background, is_own(&goal)[6]), (false, false), "{more}");
        }
        // One that waits where others are parked keeps the ship there.
        let among_players = goal_of(&format!(r#"[{beside}, {{"do": "wait", "seconds": 5, "parked_ok": 2}}]"#));
        assert_eq!((among_players.background, is_own(&among_players)[6]), (false, true));
    }

    #[test]
    fn a_mission_needs_the_ship_until_it_only_has_work_for_the_machines_left() {
        let mission = r#"[{"do": "undock"}, {"do": "craft", "recipe_id": 1}, {"do": "wait", "seconds": 5},
            {"do": "craft", "recipe_id": 1}, {"do": "finish_orders"}]"#;
        let needs_at = |done| {
            let mut goal = goal_of(mission);
            let GoalKind::Sequence { cursor, .. } = &mut goal.goal else { panic!("{goal:?}") };
            *cursor = done;
            goal.needs_ship()
        };
        assert_eq!([0, 1, 2, 3, 4].map(needs_at), [true, true, true, false, false]);
        // From then on the next mission has it.
        let next = ActiveGoal { id: "next".into(), ..goal_of(r#"[{"do": "undock"}]"#) };
        let has_ship = |done| {
            let mut goals = [goal_of(mission), next.clone()];
            let GoalKind::Sequence { cursor, .. } = &mut goals[0].goal else { panic!("{goals:?}") };
            *cursor = done;
            want_ship(&goals, 30_000_001).next().map(|goal| goal.id.clone())
        };
        assert_eq!([2, 3].map(has_ship), ["mission", "next"].map(|id| Some(id.to_owned())));
        assert!(!goal_of(r#"[{"do": "wait", "seconds": 5}, {"do": "craft", "recipe_id": 1}]"#).needs_ship());
        let mut goal = goal_of(r#"[{"do": "craft", "recipe_id": 1, "parked_ok": 2}, {"do": "craft", "recipe_id": 1}]"#);
        assert!(goal.needs_ship(), "among parked players");
        let GoalKind::Sequence { cursor, .. } = &mut goal.goal else { panic!("{goal:?}") };
        *cursor = 1;
        assert!(!goal.needs_ship(), "after that");
    }

    #[test]
    fn a_goal_flies_a_drill_until_it_is_past_it() {
        let flies_at = |done| {
            let mut goal = goal_of(r#"[{"do": "wait", "seconds": 5}, {"do": "kite_drill"}, {"do": "wreck_round"}]"#);
            let GoalKind::Sequence { cursor, .. } = &mut goal.goal else { panic!("{goal:?}") };
            *cursor = done;
            flies_drill(&goal.goal)
        };
        assert_eq!([0, 1, 2].map(flies_at), [true, true, false]);
        assert!(!flies_drill(&goal_of(r#"[{"do": "wreck_round"}]"#).goal));
        assert!(!flies_drill(&goal_of(r#"[{"do": "kite_drill", "unarmed": true, "ship": "Bench"}]"#).goal));
        assert!(stands_raiders(&goal_of(r#"[{"do": "kite_drill", "unarmed": true, "ship": "Bench"}]"#).goal));
    }

    #[test]
    fn a_goal_stands_raiders_except_for_spars_and_drills_that_break_off_at_a_lock() {
        let (wait, drill) = (r#"{"do": "wait", "seconds": 5}"#, r#"{"do": "kite_drill"}"#);
        let (breaks_off, round) = (r#"{"do": "kite_drill", "break_on_lock": true}"#, r#"{"do": "wreck_round"}"#);
        let spar = r#"{"do": "weave", "spar": {"with": "Mate", "pilot": "42", "min_hull": 500, "max_slug_damage": 200}}"#;
        const LEAVES_AT_A_HIT: (bool, bool) = (false, false);
        const STANDS: (bool, bool) = (true, false);
        const FLEES_LOCKS: (bool, bool) = (false, true);
        let of = |goal: &GoalKind| (stands_raiders(goal), flees_locks(goal));
        for (steps, expected) in [
            ([wait, round, wait], [STANDS, STANDS, STANDS]),
            ([drill, round, wait], [STANDS, STANDS, STANDS]),
            ([breaks_off, round, wait], [FLEES_LOCKS, STANDS, FLEES_LOCKS]),
            ([wait, drill, wait], [STANDS, STANDS, STANDS]),
            ([drill, breaks_off, wait], [STANDS, FLEES_LOCKS, FLEES_LOCKS]),
            ([breaks_off, wait, drill], [FLEES_LOCKS, FLEES_LOCKS, STANDS]),
            ([wait, spar, wait], [STANDS, LEAVES_AT_A_HIT, STANDS]),
        ] {
            let at = |done| {
                let mut goal = goal_of(&format!("[{}]", steps.join(", ")));
                let GoalKind::Sequence { cursor, .. } = &mut goal.goal else { panic!("{goal:?}") };
                *cursor = done;
                of(&goal.goal)
            };
            assert_eq!([0, 1, 2].map(at), expected, "{steps:?}");
        }
        assert_eq!(of(&goal_of(&format!("[{drill}]")).goal), STANDS);
    }

    #[test]
    fn a_goal_flees_raiders_where_it_works_beside_something() {
        let mine = r#"[{"do": "harvest", "kind": "Silicate", "yields": {"Silicate Ore": 1}, "stock": 1}]"#;
        for (steps, flees) in [
            (mine, true),
            (r#"[{"do": "extract"}]"#, true),
            (r#"[{"do": "take_nearby", "type": "Silicate Ore"}]"#, true),
            (r#"[{"do": "loot_nearby"}]"#, true),
            (r#"[{"do": "wait", "seconds": 5}, {"do": "loot_nearby"}]"#, false),
            (r#"[{"do": "wreck_round", "lookouts": [{"point": [1, 2, 3], "beacons": [[4, 5, 6]]}]}]"#, false),
        ] {
            assert_eq!(flees_raiders(&[goal_of(steps)], 30_000_001), flees, "{steps}");
        }
    }

    /// A cool ship in shade.
    pub(crate) fn ship_at_rest() -> SafetySnapshot {
        let ship = json!({"in_space": true, "ball_id": "self-1", "position": [10_000.0, 0.0, 0.0], "speed": 0.0});
        let temperature = json!({"external": 3.0, "internal": 40.0, "overheat_at": 500.0});
        let shell = json!({"shell_points": 2.0, "shell_points_cap": 100.0});
        let vitals = json!({"hull_hp": 2_000.0, "capacitor": 200.0, "capacitor_capacity": 250.0, "fuel": 900.0});
        let limits = SafetyLimits::default();
        crate::safety::snapshot_from_values(&ship, &temperature, &shell, &vitals, &json!({}), &limits)
    }

    #[test]
    fn a_jump_is_over_once_the_ship_is_in_another_system() {
        let mut goal = goal_of(r#"[{"do": "jump", "gate_to": "SYS-B"}]"#);
        let mut world = world_of(ship_at_rest());
        // While the game loads a system it names none.
        for (system, internal_k, wanted) in [
            (30_000_001, 40.0, "Propose"),
            (30_000_001, 40.0, "Propose"),
            (0, 40.0, "Propose"),
            // The ship waits until it is cool enough to go through.
            (30_000_001, 5_000.0, "Held"),
            (30_000_002, 5_000.0, "Done"),
        ] {
            (world.snap.solar_system_id, world.ws.internal_k) = (system, internal_k);
            let wants = format!("{:?}", goal.tick(&world));
            assert!(wants.starts_with(wanted), "in {system} at {internal_k} K: {wants}");
        }
    }

    #[test]
    fn a_step_that_comes_before_a_drill_is_told_how_far_the_drill_reaches() {
        let world = world_of(ship_at_rest());
        let reach_m = |steps: &str| match goal_of(steps).tick(&world) {
            GoalTick::Propose(proposals) => match &proposals[0].command {
                ShipCommand::ExecuteStep { drill_reach_m, .. } => *drill_reach_m,
                command => panic!("{command:?}"),
            },
            told => panic!("{told:?}"),
        };
        let travel = r#"{"do": "flight", "to": "object", "target": {"type": "Frail Mycena"}, "gap": 10000}"#;
        assert_eq!(reach_m(&format!(r#"[{travel}, {{"do": "kite_drill", "max_range_m": 20000}}]"#)), Some(20_000.0));
        assert_eq!(reach_m(&format!(r#"[{travel}, {{"do": "kite_drill"}}]"#)), Some(43_000.0));
        assert_eq!(reach_m(&format!(r#"[{travel}, {{"do": "wreck_round"}}]"#)), None);
        assert_eq!(reach_m(&format!("[{travel}]")), None);
    }

    #[test]
    fn a_recharge_fails_when_the_ship_cannot_hold_as_much_or_gets_no_power() {
        let mut world = world_of(ship_at_rest());
        let mut at = |goal: &mut ActiveGoal, seconds: u64, charge: f64| {
            (world.now_ms, world.snap.capacitor) = (1_000 * seconds, charge);
            match goal.tick(&world) {
                GoalTick::Failed(why) => why,
                told => format!("{told:?}"),
            }
        };
        let mut goal = goal_of(r#"[{"do": "recharge", "to": 200}]"#);
        for (seconds, charge, told) in [
            (10, 100.0, "Blocked"),
            (69, 100.0, "Blocked"),
            (70, 100.0, "the ship does not charge, and stays at 100.0 MJ"),
            // Each try waits as long.
            (71, 100.0, "Blocked"),
            (130, 100.0, "Blocked"),
            (131, 100.5, "Blocked"),
            (190, 100.5, "Blocked"),
            (191, 100.5, "the ship does not charge"),
            (192, 200.0, "Done"),
        ] {
            let tells = at(&mut goal, seconds, charge);
            assert!(tells.starts_with(told), "{charge} MJ at {seconds} s: {tells}");
        }
        let too_much = at(&mut goal_of(r#"[{"do": "recharge", "to": 300}]"#), 200, 100.0);
        assert_eq!(too_much, "the ship cannot hold 300.0 MJ, but 250.0 MJ at most");
    }

    #[test]
    fn in_a_sun_without_shade_only_a_hot_ship_needs_an_escape_and_only_one_that_helps() {
        let mut world = world_of(SafetySnapshot { external_k: 560.0, ..ship_at_rest() });
        let ChainState::Open { contact: SafetyContact::Cover, plan: None, .. } = world.chain_state else {
            panic!("{:?}", world.chain_state)
        };
        let limits = SafetyLimits::default();
        for (internal_k, has_cast_gear, thermal_salves, is_needed) in [
            (460.0, true, 1, false),
            (505.0, false, 0, false),
            (505.0, false, 1, true),
            (505.0, true, 0, true),
        ] {
            (world.snap.internal_k, world.ws.internal_k) = (internal_k, internal_k);
            (world.has_cast_gear, world.ws.thermal_salves) = (has_cast_gear, thermal_salves);
            let told = escape_needed(&world, 0.0, &limits);
            assert_eq!(told, is_needed, "{internal_k} K, cast gear {has_cast_gear}, {thermal_salves} salves");
            // One that has begun ends where it can do no more.
            let mut escape = EscapeMode { active: true, ..EscapeMode::default() };
            let ends = matches!(escape.tick(&world, 0.0, &RunOptions::default()), EscapeTick::Resolved { .. });
            assert_eq!(ends, !is_needed, "{internal_k} K, cast gear {has_cast_gear}, {thermal_salves} salves");
        }
        world.has_cast_gear = false;
        world.snap.hull_damage = 26.0;
        assert!(escape_needed(&world, 0.0, &limits), "from an attack in any case");
    }

    #[test]
    fn a_mission_goes_on_where_an_older_version_has_left_it() {
        let dir = temp_dir("older_state");
        let path = dir.join("daemon_state.json");
        let steps = json!([
            {"kind": "undock"},
            {"kind": "refuel", "target_kg": 500.0, "amount": 3, "completed": true},
            {"kind": "refuel", "target_kg": 400.0, "explicit_to_kg": 400.0, "fuel_type": "D-Fuel", "completed": false},
            {"kind": "use_item", "item_type": "Thermal Salve", "completed": false},
            {"kind": "fly_to_point", "point": [1.0, 2.0, 3.0], "gap_m": 100.0},
            {"kind": "wait_until", "duration_ms": 5000},
            {"kind": "jump_gate", "target_ball_id": "7001"},
            {"kind": "jump_gate", "gate_to": "SYS-B", "origin_system_id": 30_000_001},
            {"kind": "delegated_step", "step": {"do": "dock", "target": "7002"}, "completed": false},
            {"kind": "seek_shade", "max_external_k": 50.0},
            {"kind": "delegated_step", "step": {"do": "travel", "point": [1.0, 2.0, 3.0], "gap": 50.0, "shade": true}, "completed": false},
            {"kind": "delegated_step", "step": {"do": "travel", "target": {"type": "Frail Mycena"}, "leap": true}, "completed": false},
            {"kind": "delegated_step", "step": {"do": "route", "point": [4.0, 5.0, 6.0]}, "completed": false},
            {"kind": "delegated_step", "step": {"do": "route", "outside": true}, "completed": false},
            {"kind": "delegated_step", "step": {"do": "shade", "radius": 5000.0}, "completed": false},
            {"kind": "delegated_step", "step": {"do": "go_home", "system_id": 30_000_001}, "completed": false},
        ]);
        let goal = json!({"kind": "sequence", "steps": steps, "cursor": 7});
        let goals = json!([
            {"id": "trip", "priority": 1, "mission_sha256": "a", "background": false, "goal": goal},
            {"id": "one", "priority": 2, "mission_sha256": "b", "background": false, "goal": steps[4]},
        ]);
        let state = json!({"version": 1, "goals": goals, "completed_missions": ["done:c"], "updated_ms": 1});
        std::fs::write(&path, state.to_string()).unwrap();
        let loaded = ArbiterState::load(&path).unwrap();
        let [trip, one] = &loaded.goals[..] else { panic!("{:?}", loaded.goals) };
        let same = goal_of(
            r#"[{"do": "undock"}, {"do": "refuel", "amount": 3, "floor_kg": 500},
                {"do": "refuel", "fuel_type": "D-Fuel", "floor_kg": 400, "to_kg": 400},
                {"do": "use", "type": "Thermal Salve"}, {"do": "flight", "to": "point", "point": [1, 2, 3], "gap": 100},
                {"do": "wait", "seconds": 5}, {"do": "jump", "target": "7001"}, {"do": "jump", "gate_to": "SYS-B"},
                {"do": "flight", "to": "dock", "target": "7002"}, {"do": "flight", "to": "shade"},
                {"do": "flight", "to": "point", "point": [1, 2, 3], "gap": 50},
                {"do": "flight", "to": "object", "target": {"type": "Frail Mycena"}, "leap": true},
                {"do": "flight", "to": "point", "point": [4, 5, 6]}, {"do": "flight", "to": "outside"},
                {"do": "flight", "to": "shade", "radius": 5000},
                {"do": "flight", "to": "home", "system_id": 30000001}]"#,
        );
        let GoalKind::Sequence { steps: mut wanted, .. } = same.goal else { panic!() };
        assert_eq!(one.goal, wanted[4]);
        for (at, was_done, had) in [(1, true, Value::Null), (7, false, json!(30_000_001))] {
            let GoalKind::DelegatedStep { completed, progress, .. } = &mut wanted[at] else { panic!() };
            (*completed, *progress) = (was_done, had);
        }
        assert_eq!(trip.goal, GoalKind::Sequence { steps: wanted, cursor: 7 });
        assert!(loaded.completed_missions.contains("done:c"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn execute_arbiter_command_sends_valid_ghost_protocol_wire_arguments() {
        let mut client = MockClient::new();
        for cmd in [
            "start_job",
            "collect_output",
            "start_mining",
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
                is_refiner: false,
                online: true,
                started_by_you: true,
                job_product: None,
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
            fitted_leap_id: Some(json!(22)),
            fitted_weapon_id: None,
            fitted_weapon_range_m: 0.0,
            fitted_weapon_aimed: false,
            has_cast_gear: false,
            craft_held_reason: None,
            ship_is_busy: false,
            active_duel_assessment: None,
            active_feral_fight: None,
            feral_must_escape: false,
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
                    exact_runs: false,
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
                    collect_mode: CollectMode::DeliverSection,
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
                &ShipCommand::SetShipPower { powered: true },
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
        assert_eq!(args_of("set_ship_power"), json!({"on": true}));
    }

    /// What a daemon without modules sees when it looks at `snap`.
    pub(crate) fn world_of(snap: SafetySnapshot) -> ArbiterWorld {
        let ws = snap.to_world_state(&[]);
        let chain_state = chain(&ws, &RiskEnvelope::default(), &SafetyCalibration::default());
        ArbiterWorld {
            tick: 1,
            now_ms: 1000,
            snap,
            ws,
            chain_state,
            industry: HashMap::new(),
            fitted_leap_id: None,
            fitted_weapon_id: None,
            fitted_weapon_range_m: 0.0,
            fitted_weapon_aimed: false,
            has_cast_gear: false,
            craft_held_reason: None,
            ship_is_busy: false,
            active_duel_assessment: None,
            active_feral_fight: None,
            feral_must_escape: false,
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
        // What the escape orders, while no goal may take the ship elsewhere.
        let orders = |escape: &mut EscapeMode, speed_mps| match escape.tick(&speed_after(speed_mps), 0.0, &options) {
            EscapeTick::Active { proposals, blocked_slots, .. } => {
                let moving = [ResourceSlot::HullMotion, ResourceSlot::CastSlot, ResourceSlot::CargoTransfer];
                assert!(moving.iter().all(|slot| slot.moves_ship() && blocked_slots.contains(slot)), "{blocked_slots:?}");
                proposals.len()
            }
            over => panic!("the ship still flies: {over:?}"),
        };
        let mut waits = escape.clone();
        assert_eq!(orders(&mut waits, 5_900.0), 0);
        // It may only be passing through a shade, on its way to one in which it stays.
        for (flies_there, stops) in [(true, 0), (false, 1)] {
            let last_escape_fly = flies_there.then_some(([10_000.0, 0.0, 0.0], 0));
            assert_eq!(orders(&mut EscapeMode { last_escape_fly, ..escape.clone() }, 60.0), stops, "{flies_there}");
        }
        // It still turns for its Leap.
        assert_eq!(orders(&mut EscapeMode { is_leaping: true, ..escape.clone() }, 15.0), 0);
        let at_rest = waits.tick(&speed_after(15.0), 0.0, &options);
        assert!(matches!(at_rest, EscapeTick::Resolved { .. }), "{at_rest:?}");
        // A goal that flies on takes the ship over at any speed.
        let mut stepped_aside = EscapeMode { stepped_aside: true, goal_flies_on: true, ..escape };
        let flies_on = stepped_aside.tick(&speed_after(5_900.0), 0.0, &options);
        assert!(matches!(flies_on, EscapeTick::Resolved { .. }), "{flies_on:?}");
    }

    #[test]
    fn a_duel_holds_fire_until_the_leap_of_the_escape_is_over() {
        let mut world = world_of(crate::safety::snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
            &json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
            &json!({"shell_points": 2.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
            &json!({"ships": [{"ball_id": "raider-1", "pilot_name": "Raider", "pilot_id": 2_000_001, "npc": false,
                "distance": 22_000.0, "attacking_me": true, "targeting_me": true}]}),
            &SafetyLimits::default(),
        ));
        (world.fitted_leap_id, world.fitted_weapon_id) = (Some(json!(101)), Some(json!(104)));
        (world.fitted_weapon_range_m, world.fitted_weapon_aimed) = (45_000.0, true);
        let rule = WhenAttacked::Fight;
        let duel = evaluate_duel_gate(None, rule, 0, Some("Raider"), Some("raider-1".into()), &[], 22_000.0, 1.0);
        world.active_duel_assessment = Some(duel);
        let overlay = std::sync::Arc::new(crate::overlay::LocalOverlay { when_attacked: rule, ..Default::default() });
        let options = RunOptions { overlay, ..RunOptions::default() };
        // Whether the escape fires, and whether it lets go of the Leap.
        let orders = |escape: &mut EscapeMode, world: &ArbiterWorld| match escape.tick(world, 0.0, &options) {
            EscapeTick::Active { proposals, .. } => {
                let has = |wanted: fn(&ShipCommand) -> bool| proposals.iter().any(|order| wanted(&order.command));
                (has(|command| matches!(command, ShipCommand::EngageTarget { .. })), has(|command| *command == ShipCommand::DeactivateLeap))
            }
            other => panic!("{other:?}"),
        };
        assert_eq!(orders(&mut EscapeMode::default(), &world), (true, false));
        // A Leap of its own that has just engaged does not show in the speed yet.
        assert_eq!(orders(&mut EscapeMode { is_leaping: true, ..EscapeMode::default() }, &world), (false, false));
        world.ws.leaping = true;
        assert_eq!(orders(&mut EscapeMode::default(), &world), (false, true));
    }

    #[test]
    fn a_duel_by_the_pilots_strategy_leaves_the_ship_to_its_helm_and_only_fires() {
        let ships = |distance_m: f64| json!({"ships": [{"ball_id": "raider-1", "pilot_name": "Raider", "pilot_id": 2_000_001,
            "npc": false, "distance": distance_m, "attacking_me": true, "targeting_me": true}]});
        let rule = WhenAttacked::Fight;
        let overlay = std::sync::Arc::new(crate::overlay::LocalOverlay { when_attacked: rule, ..Default::default() });
        let options = RunOptions { overlay, ..RunOptions::default() };
        // Inside the 12 km open range, beyond the guns' reach, and during a Leap of the helm.
        for (distance_m, leaping) in [(3_000.0, false), (60_000.0, false), (22_000.0, true)] {
            let mut world = world_of(crate::safety::snapshot_from_values(
                &json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
                &json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
                &json!({"shell_points": 2.0, "shell_points_cap": 100.0}),
                &json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
                &ships(distance_m),
                &SafetyLimits::default(),
            ));
            (world.fitted_leap_id, world.fitted_weapon_id) = (Some(json!(101)), Some(json!(104)));
            (world.fitted_weapon_range_m, world.fitted_weapon_aimed, world.ws.leaping) = (45_000.0, true, leaping);
            let mut duel = evaluate_duel_gate(None, rule, 0, Some("Raider"), Some("raider-1".into()), &[], distance_m, 1.0);
            duel.strategy = vec!["otherwise: keep 2 km, circle".into()];
            world.active_duel_assessment = Some(duel);
            let moves = fight_moves(&world).expect("a strategy with an aimed gun and a Leap");
            assert_eq!((moves.lines.len(), moves.reach_m), (1, 45_000.0));
            let EscapeTick::Active { proposals, blocked_slots, .. } = EscapeMode::default().tick(&world, 0.0, &options) else {
                panic!("the fight is an escape")
            };
            let commands: Vec<&ShipCommand> = proposals.iter().map(|order| &order.command).collect();
            assert!(matches!(commands[..], [ShipCommand::EngageTarget { .. }]), "{distance_m}: {commands:?}");
            assert!(blocked_slots.contains(&ResourceSlot::HullMotion), "no goal flies the ship meanwhile");
            // Without a Leap the helm cannot fly it, and the duel moves as before.
            world.fitted_leap_id = None;
            assert!(fight_moves(&world).is_none());
        }
    }

    #[tokio::test]
    async fn fire_back_leaves_instead_of_engaging_a_pilot_on_never_attack() {
        let ships = json!({"ships": [{"ball_id": "raider-1", "pilot_name": "Raider", "pilot_id": 2_000_001,
            "npc": false, "distance": 22_000.0, "attacking_me": true, "targeting_me": true}]});
        let snap = crate::safety::snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
            &json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
            &json!({"shell_points": 2.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
            &ships,
            &SafetyLimits::default(),
        );
        let mut tracker = InFightLensTracker::default();
        tracker.record_combat_message(10_000, &json!({"kind": "combat", "text": "26 from Raider [TAG] - Cutting Laser - Hits"}), None);
        let until_s = now_ms() / 1_000 + 3_600;
        let policy = DuelPolicy::from_json_str(&json!({
            "schema": "ghost.duel_policy.v1",
            "valid_until_utc": format!("unix:{until_s}"),
            "pilots": {"Raider": {"range_policy": [
                {"max_range_m": 50_000.0, "action": "hold_fire", "lose_p90": 0.02, "leave_lose_p90": 0.30}
            ]}}
        }).to_string()).unwrap();
        let mut world = world_of(snap);
        (world.fitted_leap_id, world.fitted_weapon_id) = (Some(json!(101)), Some(json!(104)));
        (world.fitted_weapon_range_m, world.fitted_weapon_aimed) = (45_000.0, true);
        for rule in [WhenAttacked::Defend, WhenAttacked::Fight] {
            let allowed = assess_live_duel(Some(&policy), rule, now_ms(), &world.snap, &world.ws, &tracker, &[]).unwrap();
            assert!(allowed.gate_pass, "{rule:?}: {allowed:?}");
            let blocked = assess_live_duel(Some(&policy), rule, now_ms(), &world.snap, &world.ws, &tracker, &[2_000_001]).unwrap();
            assert!(!blocked.gate_pass && blocked.action == DuelAction::Escape && blocked.reason.contains("never_attack"), "{rule:?}: {blocked:?}");
            // Even if active_duel_assessment still had gate_pass = true, EscapeMode::tick refuses to propose EngageTarget.
            world.active_duel_assessment = Some(allowed);
            let overlay = std::sync::Arc::new(crate::overlay::LocalOverlay {
                when_attacked: rule,
                never_attack: Some(vec![2_000_001]),
                ..Default::default()
            });
            let options = RunOptions { overlay, ..RunOptions::default() };
            let EscapeTick::Active { proposals, .. } = EscapeMode::default().tick(&world, 0.0, &options) else {
                panic!("expected active escape");
            };
            assert!(
                !proposals.iter().any(|p| matches!(p.command, ShipCommand::EngageTarget { .. })),
                "{rule:?}: {proposals:?}"
            );
            // Non-aimed EngageTarget also refuses before locking or activating.
            let mut non_aimed = world.clone();
            non_aimed.fitted_weapon_aimed = false;
            let mut client = gmind_client::MockClient::new();
            client.set_default("list_ships", ships.clone());
            let cmd = ShipCommand::EngageTarget { target_ball_id: "raider-1".into(), weapon_module_id: json!(104) };
            let err = execute_arbiter_command(&mut client, &non_aimed, &cmd, 0.0, &options).await.unwrap_err().to_string();
            assert!(err.contains("never_attack"), "{err}");
            assert!(!client.history().iter().any(|r| r.command == "lock_target" || r.command == "activate_module"));
        }
        // Unarmed and pilot drills do not pre-warm guns via flies_drill.
        let goal_of = |json: &str| {
            let steps = crate::step::parse_mission_str(json).unwrap();
            mission_to_active_goal("g", 1, "sha", &steps).unwrap()
        };
        assert!(!flies_drill(&goal_of(r#"[{"do": "kite_drill", "unarmed": true}]"#).goal));
        assert!(!flies_drill(&goal_of(r#"[{"do": "kite_drill", "pilot": 42001}]"#).goal));
    }

    #[tokio::test]
    async fn fire_back_holds_fire_on_missing_pilot_id_with_never_attack_and_on_empty_hull() {
        let mut tracker = InFightLensTracker::default();
        tracker.record_combat_message(10_000, &json!({"kind": "combat", "text": "26 from Raider [TAG] - Cutting Laser - Hits"}), None);
        let until_s = now_ms() / 1_000 + 3_600;
        let policy = DuelPolicy::from_json_str(&json!({
            "schema": "ghost.duel_policy.v1",
            "valid_until_utc": format!("unix:{until_s}"),
            "pilots": {"Raider": {"range_policy": [
                {"max_range_m": 50_000.0, "action": "hold_fire", "lose_p90": 0.02, "leave_lose_p90": 0.30}
            ]}}
        }).to_string()).unwrap();
        let snap_for = |ships: &Value| {
            crate::safety::snapshot_from_values(
                &json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
                &json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
                &json!({"shell_points": 2.0, "shell_points_cap": 100.0}),
                &json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
                ships,
                &SafetyLimits::default(),
            )
        };

        // Case A: pilot_id omitted while never_attack holds someone -> holds fire in assess_live_duel, EscapeMode, and EngageTarget.
        let untold = json!({"ships": [{"ball_id": "raider-1", "type_name": "", "pilot_name": "Raider",
            "npc": false, "distance": 22_000.0, "attacking_me": true, "targeting_me": true}]});
        let mut world = world_of(snap_for(&untold));
        (world.fitted_leap_id, world.fitted_weapon_id) = (Some(json!(101)), Some(json!(104)));
        (world.fitted_weapon_range_m, world.fitted_weapon_aimed) = (45_000.0, true);
        let allowed = assess_live_duel(Some(&policy), WhenAttacked::Defend, now_ms(), &world.snap, &world.ws, &tracker, &[]).unwrap();
        assert!(allowed.gate_pass, "empty never_attack still fires when pilot_id is omitted: {allowed:?}");
        let blocked = assess_live_duel(Some(&policy), WhenAttacked::Defend, now_ms(), &world.snap, &world.ws, &tracker, &[2_000_001]).unwrap();
        assert!(!blocked.gate_pass && blocked.action == DuelAction::Escape, "{blocked:?}");
        world.active_duel_assessment = Some(allowed);
        let overlay = std::sync::Arc::new(crate::overlay::LocalOverlay {
            when_attacked: WhenAttacked::Defend,
            never_attack: Some(vec![2_000_001]),
            ..Default::default()
        });
        let options = RunOptions { overlay, ..RunOptions::default() };
        let EscapeTick::Active { proposals, .. } = EscapeMode::default().tick(&world, 0.0, &options) else {
            panic!("expected active escape");
        };
        assert!(!proposals.iter().any(|p| matches!(p.command, ShipCommand::EngageTarget { .. })), "{proposals:?}");
        let mut non_aimed = world.clone();
        non_aimed.fitted_weapon_aimed = false;
        let mut client = gmind_client::MockClient::new();
        client.set_default("list_ships", untold);
        let cmd = ShipCommand::EngageTarget { target_ball_id: "raider-1".into(), weapon_module_id: json!(104) };
        let err = execute_arbiter_command(&mut client, &non_aimed, &cmd, 0.0, &options).await.unwrap_err().to_string();
        assert!(err.contains("pilot_id is not told"), "{err}");
        assert!(!client.history().iter().any(|r| r.command == "lock_target" || r.command == "activate_module"));

        // Case B: empty hull (told non-NPC ship with pilot_id: null) -> holds fire even with empty never_attack.
        let empty = json!({"ships": [{"ball_id": "raider-1", "type_name": "Assembly", "name": "Raider",
            "pilot_name": null, "pilot_id": null, "npc": false, "distance": 22_000.0, "attacking_me": true, "targeting_me": true}]});
        let mut world = world_of(snap_for(&empty));
        (world.fitted_leap_id, world.fitted_weapon_id) = (Some(json!(101)), Some(json!(104)));
        (world.fitted_weapon_range_m, world.fitted_weapon_aimed) = (45_000.0, true);
        let blocked = assess_live_duel(Some(&policy), WhenAttacked::Fight, now_ms(), &world.snap, &world.ws, &tracker, &[]).unwrap();
        assert!(!blocked.gate_pass && blocked.action == DuelAction::Escape && blocked.reason.contains("empty hull"), "{blocked:?}");
        world.active_duel_assessment = Some(DuelAssessment { gate_pass: true, action: DuelAction::HoldFire, ..blocked });
        let overlay = std::sync::Arc::new(crate::overlay::LocalOverlay {
            when_attacked: WhenAttacked::Fight,
            ..Default::default()
        });
        let options = RunOptions { overlay, ..RunOptions::default() };
        let EscapeTick::Active { proposals, .. } = EscapeMode::default().tick(&world, 0.0, &options) else {
            panic!("expected active escape");
        };
        assert!(!proposals.iter().any(|p| matches!(p.command, ShipCommand::EngageTarget { .. })), "{proposals:?}");
        let mut non_aimed = world.clone();
        non_aimed.fitted_weapon_aimed = false;
        let mut client = gmind_client::MockClient::new();
        client.set_default("list_ships", empty);
        let err = execute_arbiter_command(&mut client, &non_aimed, &cmd, 0.0, &options).await.unwrap_err().to_string();
        assert!(err.contains("empty hull"), "{err}");
        assert!(!client.history().iter().any(|r| r.command == "lock_target" || r.command == "activate_module"));
    }

    /// A ship at 470 K in the sun.
    fn hot_world() -> ArbiterWorld {
        world_of(crate::safety::snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
            &json!({"external": 620.0, "internal": 505.0, "overheat_at": 500.0}),
            &json!({"shell_points": 5.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
            &json!({"ships": []}),
            &SafetyLimits::default(),
        ))
    }

    #[test]
    fn a_hot_ship_escapes_to_its_missions_own_shade_unless_another_is_nearer() {
        let mut world = hot_world();
        let mut plan = evaluate_backup_decision(&world.ws).1.unwrap();
        let other = [40_000.0, 0.0, 0.0];
        plan.primitive = BackupPrimitive::Shade {
            occluder_ball_id: "rock-1".into(),
            point: other,
            use_leap: true,
            from_atlas_fallback: false,
            in_kill_zone: false,
            despawnable: false,
            undock_first: false,
        };
        world.chain_state = ChainState::Closed { best_backup: plan.clone(), reason: String::new() };
        world.fitted_leap_id = Some("9".into());
        // The ship is at 10 km, so the other shade is 30 km away.
        let (as_near, farther) = ([10_000.0, 30_000.0, 0.0], [10_000.0, 31_000.0, 0.0]);
        let flies_to = |escape: &mut EscapeMode, world: &ArbiterWorld| {
            let tick = escape.tick(world, 0.0, &RunOptions::default());
            let EscapeTick::Active { proposals, .. } = tick else { panic!("{tick:?}") };
            proposals.iter().find_map(|order| match order.command {
                ShipCommand::FlyToPoint { point, .. } => Some(point),
                _ => None,
            })
        };
        let goes_to = |world: &ArbiterWorld, goal_shade: Option<Vec3>, from_someone: bool| {
            flies_to(&mut EscapeMode { goal_shade, from_someone, ..EscapeMode::default() }, world)
        };
        assert_eq!(goes_to(&world, None, false), Some(other));
        assert_eq!(goes_to(&world, Some(as_near), false), Some(as_near));
        assert_eq!(goes_to(&world, Some(farther), false), Some(other));

        // Whoever it has fled from may be at the goal, also when they are out of sight.
        assert_eq!(goes_to(&world, Some(as_near), true), Some(other));
        // So may players whom only the step's limit makes it leave, of whom nothing but the contact tells.
        let mut crowd = world.clone();
        crowd.chain_state =
            ChainState::Open { contact: SafetyContact::Company, plan: Some(plan), reason: String::new() };
        let mut escape = EscapeMode { goal_shade: Some(as_near), ..EscapeMode::default() };
        assert_eq!(flies_to(&mut escape, &crowd), Some(other));
        assert!(!escape.from_someone);
        // They still count once only the heat is left to escape from, and no more in the next escape.
        escape.clear_escape_fly();
        assert_eq!(flies_to(&mut escape, &world), Some(other));
        escape.clear_escape_fly();
        escape.active = false;
        assert_eq!(flies_to(&mut escape, &world), Some(as_near));
        // Nor does it go to a goal in a place that the plan would avoid.
        let [mut kill_zone, mut hazard_zone, mut raider] = [world.clone(), world.clone(), world];
        kill_zone.ws.kill_zones = vec![(as_near, 5_000.0)];
        hazard_zone.ws.hazard_zones = vec![(as_near, 5_000.0)];
        raider.ws.nearby_raiders = vec![ghost_world::safety_filter::NearbyRaider {
            ball_id: "raider-1".into(),
            name: "Raider".into(),
            distance_m: 65_000.0,
            attacking_me: false,
            targeting_me: false,
            pos: Some([10_000.0, 65_000.0, 0.0]),
        }];
        for (what, world) in [("kill zone", kill_zone), ("hazard zone", hazard_zone), ("raider", raider)] {
            assert_eq!(goes_to(&world, Some(as_near), false), Some(other), "{what}");
        }
    }

    /// A hot ship whose escape leads into a shade 30 km away, along x.
    fn hot_world_with_shade() -> ArbiterWorld {
        let mut world = hot_world();
        let mut plan = evaluate_backup_decision(&world.ws).1.unwrap();
        plan.primitive = BackupPrimitive::Shade {
            occluder_ball_id: "rock-1".into(),
            point: [40_000.0, 0.0, 0.0],
            use_leap: true,
            from_atlas_fallback: false,
            in_kill_zone: false,
            despawnable: false,
            undock_first: false,
        };
        world.chain_state = ChainState::Closed { best_backup: plan, reason: String::new() };
        world.fitted_leap_id = Some("9".into());
        world
    }

    #[test]
    fn an_escape_ends_a_leap_that_nobody_holds_and_that_leads_away_from_its_shade() {
        // (speed along x, speed limit, the limit at rest before, whether a leg holds the Leap, whether the ship is stopped)
        for (along_mps, limit_mps, at_rest_mps, is_leaping, stops) in [
            (-6_000.0, 6_100.0, None, false, true),
            (-6_000.0, 6_100.0, Some(77.7), false, true),
            (6_000.0, 6_100.0, Some(77.7), false, false),
            (-6_000.0, 6_100.0, Some(77.7), true, false),
            (-6_000.0, 77.7, Some(77.7), false, false),
            // Engines this fast are no Leap.
            (-700.0, 777.0, Some(777.0), false, false),
        ] {
            let mut world = hot_world_with_shade();
            (world.ws.vel, world.ws.leaping) = ([along_mps, 0.0, 0.0], true);
            (world.snap.speed, world.snap.max_speed) = (f64::abs(along_mps), Some(limit_mps));
            let mut escape = EscapeMode { is_leaping, ..EscapeMode::default() };
            escape.note_engine_limit(world.snap.ship_ball_id.as_deref(), 0.0, at_rest_mps);
            escape.note_engine_limit(
                world.snap.ship_ball_id.as_deref(),
                world.snap.speed,
                world.snap.max_speed,
            );
            let tick = escape.tick(&world, 0.0, &RunOptions::default());
            let EscapeTick::Active { proposals, .. } = tick else { panic!("{tick:?}") };
            let case = format!("{along_mps} m/s of {limit_mps}, held: {is_leaping}: {proposals:?}");
            assert_eq!(proposals.iter().any(|p| p.command == ShipCommand::Stop), stops, "{case}");
            if stops {
                assert!(!proposals.iter().any(|p| matches!(p.command, ShipCommand::FlyToPoint { .. })), "{case}");
                assert!(escape.last_escape_fly.is_none(), "the next tick plans anew");
            }
        }
    }

    #[test]
    fn a_ship_that_coasts_into_its_shade_gets_no_leap_there() {
        let mut world = hot_world();
        let mut plan = evaluate_backup_decision(&world.ws).1.unwrap();
        let point = [40_000.0, 0.0, 0.0];
        plan.primitive = BackupPrimitive::Shade {
            occluder_ball_id: "rock-1".into(),
            point,
            use_leap: true,
            from_atlas_fallback: false,
            in_kill_zone: false,
            despawnable: false,
            undock_first: false,
        };
        world.chain_state = ChainState::Closed { best_backup: plan, reason: String::new() };
        world.fitted_leap_id = Some("9".into());
        for (coasts_m, leaps) in [(0.0, true), (30_000.0, false)] {
            world.ws.vel = [coasts_m / world.ws.ship_params.tau_s(), 0.0, 0.0];
            let tick = EscapeMode::default().tick(&world, 0.0, &RunOptions::default());
            let EscapeTick::Active { proposals, .. } = tick else { panic!("{tick:?}") };
            let flies = |order: &CommandProposal| match order.command {
                ShipCommand::FlyToPoint { point: to, activate_leap, .. } => Some((to, activate_leap)),
                _ => None,
            };
            assert_eq!(proposals.iter().find_map(flies), Some((point, leaps)), "coasts {coasts_m} m");
        }
    }

    #[test]
    fn an_escape_is_over_in_the_shade_where_the_ship_rests_and_not_in_one_farther_away() {
        let mut world = hot_world();
        let mut plan = evaluate_backup_decision(&world.ws).1.unwrap();
        plan.primitive = BackupPrimitive::Shade {
            occluder_ball_id: "rock-1".into(),
            point: [43_000.0, 0.0, 0.0],
            use_leap: true,
            from_atlas_fallback: false,
            in_kill_zone: false,
            despawnable: false,
            undock_first: false,
        };
        world.chain_state = ChainState::Closed { best_backup: plan, reason: String::new() };
        world.fitted_leap_id = Some("9".into());
        let mut escape = EscapeMode::default();
        let mut flies = |world: &ArbiterWorld| match escape.tick(world, 0.0, &RunOptions::default()) {
            EscapeTick::Active { proposals, .. } => {
                Some(proposals.iter().any(|order| matches!(order.command, ShipCommand::FlyToPoint { .. })))
            }
            _ => None,
        };
        assert_eq!(flies(&world), Some(true), "hot in the sun");
        // It has come to rest in the shade of something else, and is still hot inside.
        (world.snap.external_k, world.snap.speed) = (2.7, 0.0);
        for (at_s, internal_k, triggered, still_flies) in [
            (60, 478.0, true, Some(false)),
            (90, 371.0, true, Some(false)),
            (300, 20.0, false, None),
        ] {
            (world.now_ms, world.snap.internal_k, world.ws.internal_k, world.snap.heat_triggered) =
                (at_s * 1_000, internal_k, internal_k, triggered);
            assert_eq!(flies(&world), still_flies, "{internal_k} K inside");
        }
    }

    #[test]
    fn an_escape_says_what_the_ship_gets_away_from() {
        let mut world = hot_world();
        let best_backup = evaluate_backup_decision(&world.ws).1.unwrap();
        world.chain_state = ChainState::Closed { best_backup, reason: String::new() };
        for (hull_damage, why) in [(0.0, "it is 505 K hot inside, in the sun"), (26.0, "it has been attacked")] {
            world.snap.hull_damage = hull_damage;
            let tick = EscapeMode::default().tick(&world, 0.0, &RunOptions::default());
            let EscapeTick::Active { reason, .. } = tick else { panic!("{tick:?}") };
            assert_eq!(reason, why);
        }
    }

    #[test]
    fn an_escape_keeps_away_from_raiders_whom_it_has_to_leave() {
        let mut world = hot_world();
        let best_backup = evaluate_backup_decision(&world.ws).1.unwrap();
        world.chain_state = ChainState::Closed { best_backup, reason: String::new() };
        // From the heat alone, beside raiders who could not kill the ship, and from some who could.
        for (raiders, could_kill) in [(false, false), (true, false), (true, true)] {
            let threats = &mut world.ws.threats;
            (threats.npc_fire_only, threats.known_hostile_evade, threats.leap_first) = (raiders, could_kill, could_kill);
            let mut escape = EscapeMode::default();
            escape.tick(&world, 0.0, &RunOptions::default());
            assert!(escape.active && escape.from_someone == could_kill, "{raiders} {could_kill}");
            // Only from players who do nothing does it step aside, which a goal outlives.
            assert!(!escape.stepped_aside, "{raiders} {could_kill}");
        }
    }

    #[test]
    fn an_escape_uses_no_salve_while_the_ship_is_still_immune_to_heat() {
        let mut world = hot_world();
        let mut plan = evaluate_backup_decision(&world.ws).1.unwrap();
        (plan.use_thermal_salve, world.ws.thermal_salves, world.now_ms) = (true, 4, now_ms());
        world.chain_state = ChainState::Open { contact: SafetyContact::Heat, plan: Some(plan), reason: String::new() };
        for heat_immune in [true, false] {
            world.ws.heat_immune = heat_immune;
            let tick = EscapeMode::default().tick(&world, 0.0, &RunOptions::default());
            let EscapeTick::Active { proposals, .. } = tick else { panic!("{tick:?}") };
            let salved = proposals.iter().any(|order| matches!(order.command, ShipCommand::UseConsumable { .. }));
            assert_eq!(salved, !heat_immune, "{proposals:?}");
        }
    }

    #[test]
    fn hot_sunlit_ship_with_no_backup_plan_wraps_thermal_salve() {
        let mut world = hot_world();
        world.has_cast_gear = false;
        world.ws.occluders.clear();
        world.ws.thermal_salves = 5;
        world.ws.heat_immune = false;
        world.snap.internal_k = 505.0;
        world.snap.external_k = 520.0;
        world.snap.overheat_at_k = 500.0;
        world.now_ms = now_ms();
        world.chain_state = ChainState::Open {
            contact: SafetyContact::Cover,
            plan: None,
            reason: "no shade or cast gear".into(),
        };
        let tick = EscapeMode::default().tick(&world, 0.0, &RunOptions::default());
        let EscapeTick::Active { proposals, .. } = tick else { panic!("{tick:?}") };
        assert!(
            proposals.iter().any(|o| matches!(
                &o.command,
                ShipCommand::UseConsumable { type_name } if type_name == "Thermal Salve"
            )),
            "expected Thermal Salve wrap when hot with no backup plan: {proposals:?}"
        );
    }

    #[test]
    fn hot_sunlit_closed_hold_at_rest_does_not_lock_in_safe_stop() {
        let mut world = hot_world();
        world.has_cast_gear = false;
        world.ws.occluders.clear();
        world.ws.thermal_salves = 0;
        world.snap.speed = 5e-6;
        world.snap.external_k = 464.8;
        world.snap.internal_k = 469.8;
        world.snap.overheat_at_k = 500.0;
        world.chain_state = ChainState::Closed {
            best_backup: BackupPlan {
                primitive: BackupPrimitive::Hold,
                use_thermal_salve: false,
                recharge_to_mj: None,
                outcome: ghost_world::safety_filter::RolloutOutcome {
                    survived_to_safe: true,
                    arrives_alive: true,
                    survival_time_s: 300.0,
                    is_hold: true,
                    new_shell_injuries: 0.0,
                    hull_lost_frac: 0.0,
                    salves_used: 0,
                    time_to_safe_s: 0.0,
                    peak_heat_grace: 0.0,
                    peak_internal_k: 469.8,
                    end_cap_mj: 250.0,
                    certified: true,
                    in_kill_zone: false,
                    from_atlas_fallback: false,
                },
            },
            reason: "nominal".into(),
        };
        // 1. In 464.8 K sunlight (464.8 + 20 = 484.8 K < 500 K overheat), sunlight alone cannot
        // overheat the ship, so escape_needed is false and travel/rest is never interrupted.
        assert!(
            !escape_needed(&world, 0.0, &SafetyLimits::default()),
            "464.8 K sunlight cannot reach 500 K overheat and must not trigger escape"
        );

        // 2. In overheating 520 K sunlight at 505 K inside with ChainState::Closed(Hold) and no known shade,
        // EscapeMode resolves cleanly instead of locking in "hold safe stop (Inflight)" and blocking shade missions.
        world.snap.external_k = 520.0;
        world.snap.internal_k = 505.0;
        let mut escape = EscapeMode::default();
        let tick = escape.tick(&world, 0.0, &RunOptions::default());
        assert!(matches!(tick, EscapeTick::Resolved { drop_foreground: false, .. }), "{tick:?}");
        assert!(!escape.active);

        let mut active_escape = EscapeMode { active: true, ..EscapeMode::default() };
        let tick2 = active_escape.tick(&world, 0.0, &RunOptions::default());
        assert!(matches!(tick2, EscapeTick::Resolved { drop_foreground: false, .. }), "{tick2:?}");
        assert!(!active_escape.active);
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
            fitted_leap_id: Some(json!(22)),
            fitted_weapon_id: None,
            fitted_weapon_range_m: 0.0,
            fitted_weapon_aimed: false,
            has_cast_gear: true,
            craft_held_reason: None,
            ship_is_busy: false,
            active_duel_assessment: None,
            active_feral_fight: None,
            feral_must_escape: false,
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
            fitted_leap_id: Some(json!(22)),
            fitted_weapon_id: None,
            fitted_weapon_range_m: 0.0,
            fitted_weapon_aimed: false,
            has_cast_gear: false,
            craft_held_reason: None,
            ship_is_busy: false,
            active_duel_assessment: None,
            active_feral_fight: None,
            feral_must_escape: false,
        };
        assert!(should_use_leap(&world, 98_000.0), "98 km dropped Leap in sunlight must resume at 175 MJ");
        assert!(should_use_leap(&world, 500_000.0), "500 km multi-tank leg in sunlight must resume at 68% cap");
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
            file: Some(path.clone()),
            ..ArbiterState::default()
        };
        st.save().unwrap();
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
        st.file = None;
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
            recharge_to_mj: None,
            outcome: ghost_world::safety_filter::RolloutOutcome {
                survived_to_safe: true,
                arrives_alive: true,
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
            friends: vec![],
            in_space: true,
            ship_ball_id: Some("self-1".into()),
            ship_name: "Scout".into(),
            ship_type: "Reflex".into(),
            solar_system_id: 30_000_001,
            position: Some([0.0, 0.0, 0.0]),
            velocity: [0.0; 3],
            speed: 0.0,
            max_speed: None,
            ship_radius_m: None,
            sublight_max_mps: None,
            tau_s: None,
            throttle: None,
            external_k: 650.0,
            internal_k: 200.0,
            overheat_at_k: 500.0,
            shell_points: 0.0,
            shell_points_cap: 100.0,
            heat_grace: 0.0,
            heat_armed: true,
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
            power_output: None,
            power_load: None,
            fuel_burn_per_minute: None,
            warp_burn_per_second: None,
            thermal_model: None,
            fuel: Some(400.0),
            fuel_capacity: Some(1500.0),
            fuel_missing_tank: false,
            c_fuel_bay_kg: 0.0,
            d_fuel_bay_kg: 0.0,
            fuel_by_tank: Vec::new(),
            danger: None,
            stronger: Vec::new(),
            can_power_up: false,
            stranded: false,
            nearby_players: Vec::new(),
            all_players: Vec::new(),
            npcs: Vec::new(),
            raid: None,
            raiders_are_dangerous: false,
            stands_raiders: false,
            hit_by_another: false,
            leap_out_mps: None,
            since_landing_s: None,
            aggressors: Vec::new(),
            left_only: false,
        };
        let world1 = ArbiterWorld {
            tick: 1,
            now_ms: 10_000,
            snap: snap.clone(),
            ws: ws.clone(),
            chain_state: ChainState::Open {
                contact: SafetyContact::Hit,
                reason: "under fire".into(),
                plan: Some(plan.clone()),
            },
            industry: HashMap::new(),
            fitted_leap_id: Some(json!(101)),
            fitted_weapon_id: None,
            fitted_weapon_range_m: 0.0,
            fitted_weapon_aimed: false,
            has_cast_gear: false,
            craft_held_reason: None,
            ship_is_busy: false,
            active_duel_assessment: None,
            active_feral_fight: None,
            feral_must_escape: false,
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

    /// A ship with a Leap, casting gear and `cap_mj` left that moves away from Raider at `mps`, while Raider is `km` away
    /// and attacks it.
    fn chased(km: f64, mps: f64, cap_mj: f64) -> ArbiterWorld {
        let mut world = away_from_raider(km, mps, cap_mj, true);
        world.ws.threats.attacker_pos = Some([0.0, 0.0, km * 1e3]);
        world
    }

    fn away_from_raider(km: f64, mps: f64, cap_mj: f64, attacks: bool) -> ArbiterWorld {
        let mut world = world_of(crate::safety::snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": [0.0, 0.0, 0.0],
                "velocity": [0.0, 0.0, -mps], "speed": mps.abs()}),
            &json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
            &json!({"shell_points": 2.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": cap_mj, "capacitor_capacity": 250.0,
                "fuel": 400.0}),
            &json!({"ships": [{"ball_id": "raider-1", "pilot_name": "Raider", "pilot_id": 2_000_001, "npc": false,
                "distance": km * 1e3, "attacking_me": attacks, "targeting_me": attacks}]}),
            &SafetyLimits::default(),
        ));
        let place = |ship: &NearbyShipSummary| ship.at([0.0, 0.0, km * 1e3]);
        world.ws.nearby_players = world.snap.all_players.iter().map(place).collect();
        (world.fitted_leap_id, world.ws.ship_params.has_online_leap) = (Some(json!(101)), true);
        world.has_cast_gear = true;
        world
    }

    /// The options of a ship that knows Raider for a laser ship with this top speed of its Leap.
    fn knows_raider(leap_mps: f64) -> RunOptions {
        let arms = json!({"pilots": {"Raider": {"Cutting Laser": 1}}, "leap_mps": {"Raider": leap_mps}});
        let arms = std::sync::Arc::new(serde_json::from_value(arms).unwrap());
        RunOptions { limits: SafetyLimits { arms, ..SafetyLimits::default() }, ..RunOptions::default() }
    }

    /// Whether this tick casts, and how far away the point is that it Leaps to.
    fn goes(escape: &mut EscapeMode, world: &ArbiterWorld, options: &RunOptions) -> (bool, Option<f64>) {
        let EscapeTick::Active { proposals, .. } = escape.tick(world, 0.0, options) else { return (false, None) };
        let leaps_to = |order: &CommandProposal| match order.command {
            ShipCommand::FlyToPoint { point, activate_leap: true, .. } => Some(norm(sub(point, world.ws.pos)).round()),
            _ => None,
        };
        let casts = proposals.iter().any(|order| order.command == ShipCommand::EscapeCast);
        (casts, proposals.iter().find_map(leaps_to))
    }

    #[test]
    fn an_escape_leaps_on_as_long_as_a_player_could_reach_the_ship_before_its_cast_ends() {
        // From its order until it takes the ship away a cast needs 39 s, in which this Raider comes 81 km nearer and then
        // reaches 12 km. This ship comes to rest 26 km farther on from 7 km/s.
        const FAR: (bool, Option<f64>) = (false, Some(1_900_000.0));
        const CAST: (bool, Option<f64>) = (true, None);
        let (laser, slow, unknown) = (knows_raider(2_078.0), knows_raider(500.0), RunOptions::default());
        // Raider has attacked the ship, which from beyond 100 km alone is no reason to leave.
        let attacked = || EscapeMode { from_a_player: true, ..EscapeMode::default() };
        for (what, options, world, wanted) in [
            ("could come in time", &laser, chased(92.0, 0.0, 250.0), FAR),
            ("could not", &laser, chased(94.0, 0.0, 250.0), CAST),
            ("could not come after it where it coasts to", &laser, chased(75.0, 7_000.0, 250.0), CAST),
            ("could where it coasts to", &laser, chased(110.0, -7_000.0, 250.0), FAR),
            ("reaches it still, though not where it coasts to", &slow, chased(11.0, 7_000.0, 250.0), FAR),
            ("may have the best that is common", &unknown, chased(322.0, 0.0, 250.0), FAR),
            ("could not even with that", &unknown, chased(324.0, 0.0, 250.0), CAST),
            ("no charge for a Leap", &laser, chased(60.0, 0.0, 39.0), CAST),
        ] {
            assert_eq!(goes(&mut attacked(), &world, options), wanted, "{what}");
        }
        // Right after a landing the game takes the next cast only 20.5 s later.
        let mut landed = chased(120.0, 0.0, 250.0);
        landed.snap.since_landing_s = Some(2.0);
        assert_eq!(goes(&mut attacked(), &landed, &laser), FAR);
        // Others who do nothing may do so once the ship lies still.
        let mut others = chased(94.0, 0.0, 250.0);
        let other = json!({"ball_id": "other-1", "pilot_name": "Other", "pilot_id": 2_000_002, "distance": 200_000.0});
        others.snap.all_players.push(NearbyShipSummary::read(&other));
        assert_eq!(goes(&mut EscapeMode::default(), &others, &laser), FAR);
        // A ship that is too hot in the sun leaves as fast as it can, and one without casting gear Leaps as it did.
        let mut hot = chased(60.0, 0.0, 250.0);
        (hot.snap.external_k, hot.snap.internal_k, hot.ws.external_k, hot.ws.internal_k) = (560.0, 505.0, 560.0, 505.0);
        assert_eq!(goes(&mut EscapeMode::default(), &hot, &laser), CAST);
        let without = ArbiterWorld { has_cast_gear: false, ..chased(60.0, 0.0, 250.0) };
        let (casts, leaps_m) = goes(&mut EscapeMode::default(), &without, &laser);
        assert!(!casts && leaps_m.is_some_and(|m| m < 100_000.0), "{leaps_m:?}");
        // Where the Leap has just not started, the ship casts from where it is, unless Raider is right beside it.
        for (km, casts) in [(60.0, true), (14.0, false)] {
            let world = chased(km, 0.0, 250.0);
            let mut escape = EscapeMode::default();
            escape.note_leap_refused(world.now_ms);
            assert_eq!(goes(&mut escape, &world, &laser).0, casts, "from {km} km");
        }
    }

    #[test]
    fn shielded_or_unrelated_bystander_does_not_keep_escape_hunted_or_leaping_on() {
        use crate::shields::{ShieldState, TargetShieldReading};

        let raised = TargetShieldReading {
            state: ShieldState::Raised,
            read_ms: Some(1_000),
            age_s: Some(1.0),
            power_until_ms: None,
            power_left_s: None,
        };
        let opts = RunOptions::default();

        // 1. A non-attacking player at 47 km with Displacement Shield raised cannot prolong an escape or trigger
        // "leap on, as a player could reach the ship before a cast ends (Inflight)".
        let mut world = away_from_raider(47.0, 0.0, 250.0, false);
        world.snap.all_players[0].target_shield = Some(raised);
        let mut esc = EscapeMode { from_a_player: true, ..EscapeMode::default() };
        assert_eq!(goes(&mut esc, &world, &opts), (false, None));

        // 2. Once the original attacker (`raider-1`) is gone, an unrelated non-stronger bystander (`bystander-2`)
        // with shield unknown at 47 km does not keep `is_hunted` true or prolong the escape.
        let mut esc_specific = EscapeMode {
            from_a_player: true,
            fleeing_balls: HashSet::from(["raider-1".to_owned()]),
            ..EscapeMode::default()
        };
        let mut world_bystander = away_from_raider(47.0, 0.0, 250.0, false);
        world_bystander.snap.all_players[0].ball_id = "bystander-2".into();
        world_bystander.ws.nearby_players[0].ball_id = "bystander-2".into();
        assert_eq!(goes(&mut esc_specific, &world_bystander, &opts), (false, None));

        // 3. If that bystander actually locks/attacks us, `is_hunted` and `leaps_on` engage immediately.
        world_bystander.snap.all_players[0].targeting_me = true;
        world_bystander.snap.aggressors = world_bystander.snap.all_players.clone();
        assert_eq!(goes(&mut esc_specific, &world_bystander, &opts), (false, Some(1_900_000.0)));
    }

    #[test]
    fn an_escape_from_a_player_goes_on_until_its_cast_even_when_they_let_go_of_the_ship() {
        let options = knows_raider(2_078.0);
        let mut escape = EscapeMode::default();
        assert_eq!(goes(&mut escape, &chased(60.0, 0.0, 250.0), &options), (false, Some(1_900_000.0)));
        let lets_go = |km, mps| away_from_raider(km, mps, 250.0, false);
        // Its Leap goes on without another order, and ends for the cast.
        (escape.is_leaping, escape.is_driven) = (true, true);
        let mut world = lets_go(50.0, 5_000.0);
        assert!(escape.is_needed(&world, 0.0, &options.limits) && !escape_needed(&world, 0.0, &options.limits));
        assert_eq!(goes(&mut escape, &world, &options), (false, None));
        world = lets_go(70.0, 7_000.0);
        assert_eq!(goes(&mut escape.clone(), &world, &options), (true, None));
        // Nor does it fly on to nowhere once nobody is in view any more.
        world.snap.all_players.clear();
        let EscapeTick::Active { proposals, .. } = escape.tick(&world, 0.0, &options) else {
            panic!("the ship still flies");
        };
        assert_eq!(proposals.iter().map(|order| &order.command).collect::<Vec<_>>(), [&ShipCommand::DeactivateLeap]);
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
            friends: vec![],
            in_space: true,
            ship_ball_id: Some("self-1".into()),
            ship_name: "Scout".into(),
            ship_type: "Reflex".into(),
            solar_system_id: 30_000_001,
            position: Some([0.0, 0.0, 0.0]),
            velocity: [0.0; 3],
            speed: 0.0,
            max_speed: None,
            ship_radius_m: None,
            sublight_max_mps: None,
            tau_s: None,
            throttle: None,
            external_k: 650.0,
            internal_k: 120.0,
            overheat_at_k: 500.0,
            shell_points: 0.0,
            shell_points_cap: 100.0,
            heat_grace: 0.0,
            heat_armed: true,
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
            power_output: None,
            power_load: None,
            fuel_burn_per_minute: None,
            warp_burn_per_second: None,
            thermal_model: None,
            fuel: Some(400.0),
            fuel_capacity: Some(1500.0),
            fuel_missing_tank: false,
            c_fuel_bay_kg: 0.0,
            d_fuel_bay_kg: 0.0,
            fuel_by_tank: Vec::new(),
            danger: None,
            stronger: Vec::new(),
            can_power_up: false,
            stranded: false,
            nearby_players: Vec::new(),
            all_players: Vec::new(),
            npcs: Vec::new(),
            raid: None,
            raiders_are_dangerous: false,
            stands_raiders: false,
            hit_by_another: false,
            leap_out_mps: None,
            since_landing_s: None,
            aggressors: Vec::new(),
            left_only: false,
        };

        // Tick 1: attacker at 5 km -> must Leap clear (NOT stationary EscapeCast) even with cast gear!
        let world1 = ArbiterWorld {
            tick: 1,
            now_ms: 10_000,
            snap: snap.clone(),
            ws: ws.clone(),
            chain_state: ChainState::Open {
                contact: SafetyContact::Hit,
                reason: "under player fire".into(),
                plan: None,
            },
            industry: HashMap::new(),
            fitted_leap_id: Some(json!(101)),
            fitted_weapon_id: None,
            fitted_weapon_range_m: 0.0,
            fitted_weapon_aimed: false,
            has_cast_gear: true,
            craft_held_reason: None,
            ship_is_busy: false,
            active_duel_assessment: None,
            active_feral_fight: None,
            feral_must_escape: false,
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
            };
            book_craft(&mut state, &mut slots, &order, &json!({}), &RunOptions::default());
            let batches = |goal: &mut ActiveGoal| match craft_order(goal) {
                Some(GoalKind::CraftOrder { completed_batches, .. }) => *completed_batches,
                other => panic!("{other:?}"),
            };
            state.goals.iter_mut().map(batches).collect::<Vec<_>>()
        };
        for (goal_id, key) in [("small", "type:emergency printer"), ("big", "type:printer")] {
            book(goal_id, ShipCommand::StartCraft { machine_key: key.into(), recipe_id: 300, runs: 5, keep: Vec::new(), exact_runs: false });
        }
        let mut collect = |recipe_id| {
            book("small", ShipCommand::CollectCraft { machine_key: "id:1".into(), recipe_id, fit: false, collect_mode: CollectMode::DeliverSection })
        };
        assert_eq!(collect(315), [0, 0], "another recipe");
        assert_eq!(collect(300), [0, 1], "the order for the other printer");

        // Stock-clipped batch (17 of 20) marks the batch completed on collect instead of requesting
        // the missing 3 runs; facility-capped batch (25 of 50) keeps the remaining 25 runs.
        let make_goal = |id: &str, runs: u32| {
            let step = json!([{"do": "craft", "module": "Emergency Processor", "recipe_id": 18, "runs": runs}]).to_string();
            mission_to_active_goal(id, 2, "sha", &crate::step::parse_mission_str(&step).unwrap()).unwrap()
        };
        let mut st = ArbiterState { goals: vec![make_goal("clipped", 20), make_goal("capped", 50)], ..ArbiterState::default() };
        let mut p_slots = parse_industry_slots(&json!({"modules": [{"module_id": 9, "name": "Emergency Processor"}]}));
        let prop = |gid: &str, cmd| CommandProposal {
            priority: 3,
            goal_id: gid.into(),
            resource: ResourceSlot::HullMotion,
            command: cmd,
            reason: String::new(),
        };
        book_craft(
            &mut st,
            &mut p_slots,
            &prop("clipped", ShipCommand::StartCraft { machine_key: "type:emergency processor".into(), recipe_id: 18, runs: 20, keep: Vec::new(), exact_runs: false }),
            &json!({"started": true, "runs": 17, "clipped_to_stock": true}),
            &RunOptions::default(),
        );
        book_craft(
            &mut st,
            &mut p_slots,
            &prop("clipped", ShipCommand::CollectCraft { machine_key: "type:emergency processor".into(), recipe_id: 18, fit: false, collect_mode: CollectMode::DeliverSection }),
            &json!({}),
            &RunOptions::default(),
        );
        match &st.goals[0].goal {
            GoalKind::CraftOrder { completed_batches, rest, .. } => {
                assert_eq!((*completed_batches, *rest), (1, 0), "stock-clipped batch must finish cleanly");
            }
            other => panic!("{other:?}"),
        }
        book_craft(
            &mut st,
            &mut p_slots,
            &prop("capped", ShipCommand::StartCraft { machine_key: "type:emergency processor".into(), recipe_id: 18, runs: 50, keep: Vec::new(), exact_runs: false }),
            &json!({"started": true, "runs": 25}),
            &RunOptions::default(),
        );
        book_craft(
            &mut st,
            &mut p_slots,
            &prop("capped", ShipCommand::CollectCraft { machine_key: "type:emergency processor".into(), recipe_id: 18, fit: false, collect_mode: CollectMode::DeliverSection }),
            &json!({}),
            &RunOptions::default(),
        );
        match &st.goals[1].goal {
            GoalKind::CraftOrder { completed_batches, runs, .. } => {
                assert_eq!((*completed_batches, *runs), (0, 25), "facility-capped batch must keep remaining 25 runs");
            }
            other => panic!("{other:?}"),
        }

        // Complete the second half of the facility-capped craft (25 + 25 = 50 of 50), then
        // verify OrderOutcome.detail for both trimmed and full crafts.
        book_craft(
            &mut st,
            &mut p_slots,
            &prop("capped", ShipCommand::StartCraft { machine_key: "type:emergency processor".into(), recipe_id: 18, runs: 25, keep: Vec::new(), exact_runs: false }),
            &json!({"started": true, "runs": 25}),
            &RunOptions::default(),
        );
        book_craft(
            &mut st,
            &mut p_slots,
            &prop("capped", ShipCommand::CollectCraft { machine_key: "type:emergency processor".into(), recipe_id: 18, fit: false, collect_mode: CollectMode::DeliverSection }),
            &json!({}),
            &RunOptions::default(),
        );

        let mut clipped_goal = st.goals.remove(0);
        clipped_goal.order_id = Some("ord-clipped".into());
        let mut capped_goal = st.goals.remove(0);
        capped_goal.order_id = Some("ord-capped".into());
        st.remember(clipped_goal);
        st.remember(capped_goal);

        let clipped_out = st.order_outcomes.get("ord-clipped").expect("clipped outcome recorded");
        assert!(clipped_out.done);
        assert!(clipped_out.text.contains("17 of 20 runs"), "{}", clipped_out.text);
        let cd = clipped_out.detail.as_ref().expect("clipped detail present");
        assert_eq!(cd["recipe_id"], json!(18));
        assert_eq!(cd["requested_runs"], json!(20));
        assert_eq!(cd["runs"], json!(17));
        assert_eq!(cd["clipped_to_stock"], json!(true));
        assert_eq!(
            cd["crafts"],
            json!([{"recipe_id": 18, "requested_runs": 20, "runs": 17, "clipped_to_stock": true}])
        );

        let capped_out = st.order_outcomes.get("ord-capped").expect("capped outcome recorded");
        assert!(capped_out.done);
        assert!(capped_out.text.is_empty(), "full multi-batch craft must not report trimmed: {}", capped_out.text);
        let fd = capped_out.detail.as_ref().expect("capped detail present");
        assert_eq!(fd["recipe_id"], json!(18));
        assert_eq!(fd["requested_runs"], json!(50));
        assert_eq!(fd["runs"], json!(50));
        assert_eq!(fd["clipped_to_stock"], json!(false));

        // Multi-step craft order where one step runs full and the next is trimmed to stock.
        let mut multi = mission_to_active_goal(
            "multi",
            1,
            "sha-multi",
            &crate::step::parse_mission_str(
                r#"[
                    {"do": "craft", "module": "Emergency Processor", "recipe_id": 69, "runs": 10},
                    {"do": "craft", "module": "Emergency Processor", "recipe_id": 70, "runs": 80}
                ]"#,
            )
            .unwrap(),
        )
        .unwrap();
        multi.order_id = Some("ord-multi".into());
        if let GoalKind::Sequence { steps, cursor } = &mut multi.goal {
            if let GoalKind::CraftOrder { completed_batches, runs_made, .. } = &mut steps[0] {
                *completed_batches = 1;
                *runs_made = 10;
            }
            if let GoalKind::CraftOrder { completed_batches, runs_made, clipped_to_stock, .. } = &mut steps[1] {
                *completed_batches = 1;
                *runs_made = 79;
                *clipped_to_stock = true;
            }
            *cursor = 2;
        }
        st.remember(multi);
        let multi_out = st.order_outcomes.get("ord-multi").expect("multi outcome recorded");
        assert!(multi_out.done);
        assert!(multi_out.text.contains("89 of 90 runs"), "{}", multi_out.text);
        let md = multi_out.detail.as_ref().expect("multi detail present");
        assert!(md.get("recipe_id").is_none());
        assert_eq!(md["requested_runs"], json!(90));
        assert_eq!(md["runs"], json!(89));
        assert_eq!(md["clipped_to_stock"], json!(true));
        assert_eq!(md["crafts"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn craft_with_leave_collects_prior_output_starts_exact_and_finishes_without_waiting() {
        let mission_json = json!([
            {"do": "craft", "module": "Small Assembler", "recipe_id": 37, "runs": 30, "leave": true}
        ])
        .to_string();
        let steps = crate::step::parse_mission_str(&mission_json).unwrap();
        let mut goal = mission_to_active_goal("leave-30", 2, "sha", &steps).unwrap();
        goal.order_id = Some("ord-leave".into());

        let mut world = world_of(ship_at_rest());
        world.industry = parse_industry_slots(&json!({
            "modules": [{
                "module_id": 44,
                "name": "Small Assembler",
                "job": {"state": "ready", "recipe_id": 37}
            }]
        }));

        // 1. Machine holds finished output from an earlier visit -> collects it first.
        let tick1 = goal.tick(&world);
        let GoalTick::Propose(orders1) = tick1 else { panic!("expected CollectCraft first, got {tick1:?}") };
        assert!(matches!(orders1[0].command, ShipCommand::CollectCraft { recipe_id: 37, fit: false, .. }));

        let mut st = ArbiterState { goals: vec![goal], ..ArbiterState::default() };
        book_craft(&mut st, &mut world.industry, &orders1[0], &json!({}), &RunOptions::default());

        // 2. Machine is now Idle -> proposes StartCraft with exact_runs: true.
        let tick2 = st.goals[0].tick(&world);
        let GoalTick::Propose(orders2) = tick2 else { panic!("expected StartCraft, got {tick2:?}") };
        assert!(matches!(
            orders2[0].command,
            ShipCommand::StartCraft { recipe_id: 37, runs: 30, exact_runs: true, .. }
        ));

        // 3. Game accepts all 30 runs -> book_craft completes the step immediately and clears
        //    active_job ownership so the job runs unattended while the mission moves on.
        book_craft(
            &mut st,
            &mut world.industry,
            &orders2[0],
            &json!({"started": true, "runs": 30}),
            &RunOptions::default(),
        );
        assert!(st.active_jobs.is_empty(), "left-running job must not pin active_jobs");
        assert!(matches!(st.goals[0].tick(&world), GoalTick::Done));
        assert_eq!(world.industry["type:small assembler"].state, IndustryJobState::Running);

        let done = st.goals.remove(0);
        st.remember(done);
        let out = st.order_outcomes.get("ord-leave").expect("leave outcome recorded");
        assert!(out.done);
        let d = out.detail.as_ref().expect("detail present");
        assert_eq!(d["recipe_id"], json!(37));
        assert_eq!(d["requested_runs"], json!(30));
        assert_eq!(d["runs"], json!(30));
        assert_eq!(d["left_running"], json!(true));
    }

    #[test]
    fn craft_order_remembers_facility_cap_across_subsequent_batches() {
        let steps = crate::step::parse_mission_str(
            r#"[{"do": "craft", "module": "Emergency Processor", "recipe_id": 12, "runs": 60}]"#,
        )
        .unwrap();
        let goal = mission_to_active_goal("refine-60", 2, "sha", &steps).unwrap();
        let mut world = world_of(ship_at_rest());
        world.industry = parse_industry_slots(&json!({
            "modules": [{"module_id": 71, "name": "Emergency Processor", "job": null}]
        }));
        let mut st = ArbiterState { goals: vec![goal], ..ArbiterState::default() };

        // Batch 1: cap unknown -> sends full 60; server reports runs=25, facility_cap=25.
        let GoalTick::Propose(p1) = st.goals[0].tick(&world) else { panic!("expected batch 1 StartCraft") };
        assert!(matches!(p1[0].command, ShipCommand::StartCraft { runs: 60, .. }));
        book_craft(
            &mut st,
            &mut world.industry,
            &p1[0],
            &json!({"started": true, "runs": 25, "facility_cap": 25}),
            &RunOptions::default(),
        );
        for slot in world.industry.values_mut() {
            slot.state = IndustryJobState::Ready;
        }
        let GoalTick::Propose(c1) = st.goals[0].tick(&world) else { panic!("expected batch 1 CollectCraft") };
        book_craft(&mut st, &mut world.industry, &c1[0], &json!({}), &RunOptions::default());

        // Batch 2: 35 remaining, cap 25 remembered -> proposes 25 directly (no wasted rejected RPC).
        let GoalTick::Propose(p2) = st.goals[0].tick(&world) else { panic!("expected batch 2 StartCraft") };
        assert!(matches!(p2[0].command, ShipCommand::StartCraft { runs: 25, .. }));
        book_craft(
            &mut st,
            &mut world.industry,
            &p2[0],
            &json!({"started": true, "runs": 25}),
            &RunOptions::default(),
        );
        for slot in world.industry.values_mut() {
            slot.state = IndustryJobState::Ready;
        }
        let GoalTick::Propose(c2) = st.goals[0].tick(&world) else { panic!("expected batch 2 CollectCraft") };
        book_craft(&mut st, &mut world.industry, &c2[0], &json!({}), &RunOptions::default());

        // Batch 3: 10 remaining (< cap 25) -> proposes 10 directly and completes.
        let GoalTick::Propose(p3) = st.goals[0].tick(&world) else { panic!("expected batch 3 StartCraft") };
        assert!(matches!(p3[0].command, ShipCommand::StartCraft { runs: 10, .. }));
        book_craft(
            &mut st,
            &mut world.industry,
            &p3[0],
            &json!({"started": true, "runs": 10}),
            &RunOptions::default(),
        );
        for slot in world.industry.values_mut() {
            slot.state = IndustryJobState::Ready;
        }
        let GoalTick::Propose(c3) = st.goals[0].tick(&world) else { panic!("expected batch 3 CollectCraft") };
        book_craft(&mut st, &mut world.industry, &c3[0], &json!({}), &RunOptions::default());
        assert!(matches!(st.goals[0].tick(&world), GoalTick::Done));
    }

    #[tokio::test]
    async fn leave_craft_polls_list_industry_until_running_seconds_left_and_tolerates_poll_error() {
        let mut world = world_of(ship_at_rest());
        world.industry = parse_industry_slots(&json!({
            "modules": [{"module_id": 44, "name": "Small Assembler", "job": null}]
        }));
        let leave_cmd = ShipCommand::StartCraft {
            machine_key: "type:small assembler".into(),
            recipe_id: 37,
            runs: 3,
            keep: Vec::new(),
            exact_runs: true,
        };
        let opts = RunOptions { poll_interval: std::time::Duration::ZERO, ..RunOptions::default() };

        // 1. First list_industry lags with job: null; second shows running + seconds_left -> stops at 2 polls.
        let mut client = MockClient::new();
        client.set_default("start_job", json!({"started": true, "runs": 3}));
        client.push_reply(
            "list_industry",
            json!({"modules": [{"module_id": 44, "name": "Small Assembler", "job": null}]}),
        );
        client.push_reply(
            "list_industry",
            json!({"modules": [{
                "module_id": 44,
                "name": "Small Assembler",
                "job": {"state": "running", "recipe_id": 37, "runs": 3, "seconds_left": 680.5}
            }]}),
        );
        let out = execute_arbiter_command(&mut client, &world, &leave_cmd, 0.0, &opts)
            .await
            .unwrap();
        assert_eq!(out["runs"], json!(3));
        assert_eq!(
            client.history().iter().filter(|c| c.command == "list_industry").count(),
            2
        );

        // 2. list_industry error must not fail the leave craft step.
        let mut err_client = MockClient::new();
        err_client.set_default("start_job", json!({"started": true, "runs": 3}));
        err_client.push_error(
            "list_industry",
            gmind_client::GameError::new(-32000, "timeout", "temporary"),
        );
        let out_err = execute_arbiter_command(&mut err_client, &world, &leave_cmd, 0.0, &opts)
            .await
            .unwrap();
        assert_eq!(out_err["runs"], json!(3));
        assert_eq!(
            err_client.history().iter().filter(|c| c.command == "list_industry").count(),
            1
        );

        // 3. Regular craft (exact_runs: false) does not issue an extra list_industry poll.
        let mut normal_client = MockClient::new();
        normal_client.set_default("start_job", json!({"started": true, "runs": 3}));
        let normal_cmd = ShipCommand::StartCraft {
            machine_key: "type:small assembler".into(),
            recipe_id: 37,
            runs: 3,
            keep: Vec::new(),
            exact_runs: false,
        };
        execute_arbiter_command(&mut normal_client, &world, &normal_cmd, 0.0, &opts)
            .await
            .unwrap();
        assert_eq!(
            normal_client.history().iter().filter(|c| c.command == "list_industry").count(),
            0
        );
    }

    #[test]
    fn heat_escape_resolves_once_shell_heat_effect_ends_below_overheat() {
        let opts = RunOptions::default();
        let mut esc = EscapeMode::default();
        let mut snap = ship_at_rest();
        snap.overheat_at_k = 500.0;
        snap.external_k = 666.0;
        snap.internal_k = 505.0;
        snap.heat_grace = 0.85;
        snap.heat_triggered = true;
        let mut world = world_of(snap);
        world.ws.atlas_shades.push([5_000.0, 0.0, 0.0]);
        world.chain_state =
            chain(&world.ws, &RiskEnvelope::default(), &SafetyCalibration::default());
        world.now_ms = 1_000;

        // 1. Trigger recoverable heat escape in 666 K sunlight at 505 K with Shell heat active.
        assert!(matches!(esc.tick(&world, 0.0, &opts), EscapeTick::Active { .. }));
        assert!(esc.from_heat && esc.recoverable, "heat escape must latch from_heat and recoverable");

        // 2. Ship enters 2.7 K shade at rest, but still at/above overheat (500 K): stays in Cooldown.
        world.snap.external_k = 2.7;
        world.ws.external_k = 2.7;
        world.snap.internal_k = 500.0;
        world.ws.internal_k = 500.0;
        world.snap.heat_grace = 0.0;
        world.ws.heat_grace = 0.0;
        world.snap.heat_triggered = false;
        world.ws.heat_triggered = false;
        world.chain_state =
            chain(&world.ws, &RiskEnvelope::default(), &SafetyCalibration::default());
        world.now_ms = 10_000;
        assert!(
            matches!(esc.tick(&world, 0.0, &opts), EscapeTick::Active { ref contact_label, .. } if contact_label == "Cooldown"),
            "heat escape must stay in Cooldown while at overheat (500 K)"
        );

        // 3. Below overheat (460 K) while heat_triggered is still true: stays in Cooldown.
        world.snap.internal_k = 460.0;
        world.ws.internal_k = 460.0;
        world.snap.heat_triggered = true;
        world.ws.heat_triggered = true;
        world.snap.heat_grace = 0.0;
        world.ws.heat_grace = 0.0;
        world.now_ms = 15_000;
        assert!(
            matches!(esc.tick(&world, 0.0, &opts), EscapeTick::Active { ref contact_label, .. } if contact_label == "Cooldown"),
            "heat escape must stay in Cooldown while heat_triggered is true"
        );

        // 4. Below overheat (460 K) with heat_triggered false but heat_grace > 0: stays in Cooldown.
        world.snap.heat_triggered = false;
        world.ws.heat_triggered = false;
        world.snap.heat_grace = 0.25;
        world.ws.heat_grace = 0.25;
        world.now_ms = 20_000;
        assert!(
            matches!(esc.tick(&world, 0.0, &opts), EscapeTick::Active { ref contact_label, .. } if contact_label == "Cooldown"),
            "heat escape must stay in Cooldown while heat_grace > 0"
        );

        // 5. Below overheat (460 K) with heat_triggered false and heat_grace == 0: resolves at once
        //    without waiting to deep-cool to 50 K.
        world.snap.heat_grace = 0.0;
        world.ws.heat_grace = 0.0;
        world.now_ms = 25_000;
        assert!(
            matches!(esc.tick(&world, 0.0, &opts), EscapeTick::Resolved { drop_foreground: false, .. }),
            "heat escape must resolve as soon as below overheat with heat_triggered=false and heat_grace=0"
        );
        assert!(!esc.from_heat);
    }

    /// Print steps for the ship's printer, each for a job of its own.
    pub(crate) fn prints(jobs: usize) -> String {
        json!(vec![json!({"do": "craft", "module_id": PRINTER_ID, "recipe_id": 300, "runs": 5}); jobs]).to_string()
    }

    /// A stack file that missions are put on without a priority, and the daemon's list of goals that follows it.
    struct SharedStack {
        dir: std::path::PathBuf,
        watch: StackWatch,
        state: ArbiterState,
        status: DaemonStatus,
    }

    impl SharedStack {
        const FLIGHT: &str = r#"[{"do": "undock"}, {"do": "wait", "seconds": 9}, {"do": "flight", "to": "shade"}]"#;
        const ROUND: &str = r#"[{"do": "undock"}, {"do": "wreck_round", "repeat": true}]"#;

        fn new(tag: &str) -> Self {
            let dir = temp_dir(tag);
            crate::stack::save_stack_file(&dir.join("stack.toml"), &crate::stack::StackFile::default()).unwrap();
            let watch = StackWatch::new(dir.join("stack.toml"));
            let status = DaemonStatus { solar_system_id: Some(5), ..DaemonStatus::for_current_process("", 0, None) };
            let state = ArbiterState { file: Some(dir.join("daemon_state.json")), ..ArbiterState::default() };
            Self { dir, watch, state, status }
        }

        fn path(&self) -> std::path::PathBuf {
            self.dir.join("stack.toml")
        }

        fn saved(&mut self) -> crate::stack::SavedWork {
            self.state.save().unwrap();
            crate::daemon::write_daemon_status(&self.dir.join("status.json"), &self.status);
            crate::stack::SavedWork::load(&self.dir.join("status.json")).unwrap()
        }

        /// Puts a mission on the stack, and lets the daemon take that up. Returns what is on it then.
        fn add(&mut self, id: &str, mission: &str) -> Vec<(String, u32)> {
            std::fs::write(self.dir.join(format!("{id}.json")), crate::mission::declared(mission)).unwrap();
            self.add_file(id, &format!("{id}.json"))
        }

        fn add_file(&mut self, id: &str, file: &str) -> Vec<(String, u32)> {
            let (path, saved) = (self.path(), self.saved());
            let mut stack = crate::stack::load_stack_file(&path).unwrap();
            let entry =
                crate::stack::StackFileEntry { assignment_id: None, id: id.into(), priority: 0, path: file.into(), params: BTreeMap::new() };
            stack.share(entry, |entry| saved.progress(&path, entry)).unwrap();
            crate::stack::save_stack_file(&path, &stack).unwrap();
            let options = RunOptions::default();
            self.watch.follow(&mut self.state, &mut HashMap::new(), &mut self.status, None, &options);
            stack.missions.into_iter().map(|entry| (entry.id, entry.priority)).collect()
        }

        fn end(&mut self, id: &str) {
            let idx = self.state.goals.iter().position(|goal| goal.id == id).unwrap();
            retire(&mut self.state, idx, &mut self.status, &RunOptions::default());
        }

        /// What each mission on the stack does now, how many steps it has left, and when it is due.
        fn list(&mut self) -> Vec<(String, crate::stack::StackedState, usize, Option<u64>)> {
            let (path, saved) = (self.path(), self.saved());
            let stack = crate::stack::load_stack_file(&path).unwrap();
            let progress = stack.missions.iter().map(|entry| saved.progress(&path, entry).unwrap());
            progress.map(|p| (p.id, p.state, p.steps_left.len(), p.due_ms)).collect()
        }
    }

    /// A stack keeps what has ended, and an update comes in the middle of a mission.
    #[test]
    fn missions_from_before_the_flight_step_hold_up_nothing_else_on_the_stack() {
        use crate::stack::StackedState::{Ended, Failed, Flies};
        const OLDER: &str = r#"[{"do": "undock"}, {"do": "wait", "seconds": 9}, {"do": "travel", "point": [1, 2, 3]}]"#;
        let mut stack = SharedStack::new("older");
        // The version before took these up, and knew them by the hash of what they were then.
        for id in ["done", "failed", "under-way"] {
            stack.add(id, SharedStack::FLIGHT);
            if id != "under-way" {
                stack.end(id);
            }
        }
        let done = |id: &str| format!("{id}:of-then");
        stack.state.completed_missions = [done("done")].into();
        stack.state.failed_missions = [(done("failed"), "too_hot".to_owned())].into();
        let goal = stack.state.goals.iter_mut().find(|goal| goal.id == "under-way").unwrap();
        goal.mission_sha256 = Some("of-then".into());
        let GoalKind::Sequence { cursor, .. } = &mut goal.goal else { panic!("{goal:?}") };
        *cursor = 1;
        let entry = |id: &str, priority| crate::stack::StackFileEntry {
            assignment_id: None,
            id: id.into(),
            priority,
            path: format!("{id}.json"),
            params: BTreeMap::new(),
        };
        let listed = ["under-way", "done", "failed"];
        for id in listed.into_iter().chain(["never-begun"]) {
            std::fs::write(stack.dir.join(format!("{id}.json")), OLDER).unwrap();
        }
        let save = |stack: &SharedStack, ids: &[&str]| {
            let missions = ids.iter().zip(1..).map(|(id, priority)| entry(id, priority)).collect();
            crate::stack::save_stack_file(&stack.path(), &crate::stack::StackFile { format: 1, missions }).unwrap();
        };
        let follow = |stack: &mut SharedStack| {
            let peeked = stack.watch.peek_goals(&stack.state, &RunOptions::default()).unwrap();
            let changes = stack.watch.follow(&mut stack.state, &mut HashMap::new(), &mut stack.status, None, &RunOptions::default());
            let goals = |goals: &[ActiveGoal]| goals.iter().map(|goal| (goal.id.clone(), goal.steps_done())).collect::<Vec<_>>();
            assert_eq!(goals(&peeked), goals(&stack.state.goals));
            let told: Vec<_> = changes.into_iter().map(|change| (change.kind, change.mission_id)).collect();
            (told, goals(&stack.state.goals))
        };

        save(&stack, &listed);
        let under_way = ("under-way".to_owned(), 1);
        assert_eq!(follow(&mut stack), (vec![], vec![under_way.clone()]), "what has ended is not flown again");
        let is = |id: &str, state, steps_left| (id.to_owned(), state, steps_left, None);
        assert_eq!(stack.list(), [is("under-way", Flies, 2), is("done", Ended, 0), is("failed", Failed, 0)]);

        // Another mission joins beside them, and one from before that has not begun does not start.
        std::fs::write(stack.dir.join("joins.json"), prints(2)).unwrap();
        save(&stack, &["under-way", "done", "failed", "joins", "never-begun"]);
        let told = [("rejected", "never-begun"), ("added", "joins")].map(|(kind, id)| (kind.to_owned(), id.to_owned()));
        assert_eq!(follow(&mut stack), (told.to_vec(), vec![under_way, ("joins".to_owned(), 0)]));
        assert_eq!((stack.state.completed_missions.len(), stack.state.failed_missions.len()), (1, 1));
        assert!(crate::stack::load_stacked_missions_from_file(&stack.path()).is_err(), "a new order is refused");
        let _ = std::fs::remove_dir_all(&stack.dir);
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
        let (path, saved) = (stack.path(), stack.saved());
        let entries = crate::stack::load_stack_file(&path).unwrap().missions;
        let error = saved.progress(&path, &entries[1]).unwrap_err();
        assert!(format!("{error:#}").contains("print-3"), "one that has not ended needs its file: {error:#}");
        let _ = std::fs::remove_dir_all(&stack.dir);
    }

    #[test]
    fn a_mission_that_needs_more_than_it_declares_neither_joins_the_goals_nor_stays_among_them() {
        let mut stack = SharedStack::new("undeclared");
        stack.add("prints", &prints(1));
        let legacy_allow = r#"{"allow": {"scopes": ["observe"]}, "steps": [{"do": "wait", "seconds": 5}]}"#;
        let legacy_text = "mission \"Old\"\n---\nwait 5\n";
        for (id, mission, why) in [
            ("legacy-allow", legacy_allow, "allow"),
            ("legacy-text", legacy_text, "plain-text"),
        ] {
            let file = format!("{id}.json");
            std::fs::write(stack.dir.join(&file), mission).unwrap();
            let mut sf = crate::stack::load_stack_file(&stack.path()).unwrap();
            sf.missions.retain(|m| m.id == "prints");
            sf.missions.push(crate::stack::StackFileEntry {
                assignment_id: None,
                id: id.into(),
                priority: 1,
                path: file,
                params: BTreeMap::new(),
            });
            crate::stack::save_stack_file(&stack.path(), &sf).unwrap();
            stack.watch.follow(&mut stack.state, &mut HashMap::new(), &mut stack.status, None, &RunOptions::default());
            let goals: Vec<_> = stack.state.goals.iter().map(|goal| &goal.id[..]).collect();
            assert_eq!(goals, ["prints"], "{id}");
            let told = stack.status.last_event.clone().unwrap();
            assert!(told.starts_with("stack_reload_error:") && told.contains(why), "{told}");
        }
        // Clean legacy entries and verify a valid JSON mission without legacy blocks joins and flies.
        let mut sf = crate::stack::load_stack_file(&stack.path()).unwrap();
        sf.missions.retain(|m| m.id == "prints");
        crate::stack::save_stack_file(&stack.path(), &sf).unwrap();
        stack.add("valid", SharedStack::FLIGHT);
        assert_eq!(stack.state.goals[0].id, "valid");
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
        let path = stack.path();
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
        assert_eq!((booked.due_ms, state.goals[0].way_home()), (start_ms + 40 * 60_000, Some([500_000.0, 0.0, 0.0])));
        // The ship hid for half an hour first.
        assert!(book_round(&mut state, "rounds", Ok(&json!({})), start_ms + 30 * 60_000, 7, &options));
        assert_eq!(state.goals[0].next_round(), Some(&NextRound { ended_early: None, ..booked }));
    }

    #[test]
    fn a_round_that_saw_the_wrecks_exchanged_comes_back_at_the_next_exchange() {
        const MIN: u64 = 60_000;
        let steps = crate::step::parse_mission_str(r#"[{"do": "wreck_round", "repeat": true}]"#).unwrap();
        let found = json!({"new_wrecks": 3, "visited": []});
        let now = now_ms() / 1_000 * 1_000;
        let at_ms = now - 30 * MIN;
        // The system, how many minutes ago the round began, and how long after the exchange the next one is due.
        for (system, began, due_after) in [(7, 35, 66), (7, 45, 0), (8, 45, 43)] {
            let rests = [("rounds", system, now - 50 * MIN), ("waits", system, now + MIN), ("elsewhere", 9, now + MIN)];
            let goals = rests.map(|(id, solar_system_id, due_ms)| {
                let mut goal = mission_to_active_goal(id, 1, "sha", &steps).unwrap();
                let GoalKind::DelegatedStep { next, .. } = &mut goal.goal else { panic!("{goal:?}") };
                *next = Some(NextRound { due_ms, solar_system_id, ..NextRound::default() });
                goal
            });
            let mut state = ArbiterState { goals: goals.into(), ..ArbiterState::default() };
            let before = crate::exec::wreck_clock::Exchange { at_ms: at_ms - 66 * MIN, server_run: 5 };
            state.wreck_clock = Some(WreckClock::set(None, 7, before));
            let options = RunOptions { signals: Some(crate::daemon::EventSignals::new()), ..RunOptions::default() };
            for (event, after_s, wreck) in [
                ("object_added", -60.0, 1),
                ("object_added", -50.0, 2),
                ("object_removed", 0.0, 1),
                ("object_removed", 0.5, 2),
                ("object_added", 5.0, 9),
            ] {
                let id = (5_000_000_000_u64 + wreck).to_string();
                let what = json!({"ball_id": id, "item_id": id, "group_name": "Spawn Container"});
                let time = at_ms as f64 / 1_000.0 + after_s;
                options.signals.as_ref().unwrap().ingest(&json!({"event": event, "time": time, "payload": what}), None);
            }
            assert!(book_round(&mut state, "rounds", Ok(&found), now - began * MIN, system, &options));
            // It is saved for the rounds of the next session.
            let mut state: ArbiterState = serde_json::from_value(json!(state)).unwrap();
            let due = |state: &ArbiterState| [0, 1, 2].map(|goal| state.goals[goal].next_round().unwrap().due_ms);
            assert_eq!(due(&state), [at_ms + due_after * MIN, at_ms, now + MIN], "{system} {began}");
            // The clock tells nothing of another system, where no round comes sooner than after 40 minutes.
            assert!(book_round(&mut state, "rounds", Ok(&found), now, 9, &options));
            assert!(due(&state)[0] >= now + 40 * MIN, "{system} {began}");
        }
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
        // Nor has one that is still to come.
        goals.swap(0, 1);
        assert_eq!(active_step_parked_ok(&goals, 7), None);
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

    #[test]
    fn breaks_off_from_ignores_empty_ball_id_and_persists_in_arbiter_state() {
        assert_eq!(breaks_off_from(&json!({"breaks_off_from": ""})), None);
        assert_eq!(breaks_off_from(&json!({"breaks_off_from": "npc-1"})), Some("npc-1".into()));

        let dir = std::env::temp_dir().join(format!("gmind_arbiter_left_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let file = dir.join("daemon_state.json");
        let mut state = ArbiterState { file: Some(file.clone()), breaks_off_from: Some("npc-1".into()), ..ArbiterState::default() };
        state.save().unwrap();
        assert_eq!(ArbiterState::load(&file).unwrap().breaks_off_from.as_deref(), Some("npc-1"));

        state.breaks_off_from = Some(String::new());
        state.save().unwrap();
        assert_eq!(ArbiterState::load(&file).unwrap().breaks_off_from, None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn idle_ship_in_overheating_sunlight_escapes_immediately_without_waiting_for_internal_overheat() {
        let opts = RunOptions { auto_escape: true, ..RunOptions::default() };
        let make_world = |external_k: f64, internal_k: f64| {
            let snap = crate::safety::snapshot_from_values(
                &json!({"in_space": true, "ball_id": "self", "position": [1.0e11, 0.0, 0.0]}),
                &json!({"external": external_k, "internal": internal_k, "overheat_at": 500.0}),
                &json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
                &json!({"hull_hp": 2_000.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": 800.0}),
                &json!({"ships": []}),
                &opts.limits,
            );
            let ws = snap.to_world_state(&[]);
            ArbiterWorld {
                tick: 1,
                now_ms: 1_000,
                snap,
                ws,
                chain_state: ChainState::Open {
                    contact: SafetyContact::Cover,
                    plan: None,
                    reason: "no cover in sunlight".into(),
                },
                industry: Default::default(),
                fitted_leap_id: None,
                fitted_weapon_id: None,
                fitted_weapon_range_m: 0.0,
                fitted_weapon_aimed: false,
                has_cast_gear: true,
                craft_held_reason: None,
                ship_is_busy: false,
                active_duel_assessment: None,
                active_feral_fight: None,
                feral_must_escape: false,
            }
        };

        // 1. After an off_target cast or failed order in 650 K overheating sunlight (cool 150 K inside), escape immediately.
        let hot = make_world(650.0, 150.0);
        let mut leave_esc = EscapeMode { leave_sunlight: true, ..EscapeMode::default() };
        assert!(matches!(leave_esc.tick(&hot, 0.0, &opts), EscapeTick::Active { .. }));

        // 2. Without leave_sunlight at 650 K outside / 150 K inside, stays Nominal until hot.
        let mut normal_esc = EscapeMode { leave_sunlight: false, ..EscapeMode::default() };
        assert!(matches!(normal_esc.tick(&hot, 0.0, &opts), EscapeTick::Nominal));

        // 3. In 300 K mild sunlight (< overheat_at 500 K), stays Nominal even with leave_sunlight.
        let mild = make_world(300.0, 150.0);
        let mut mild_esc = EscapeMode { leave_sunlight: true, ..EscapeMode::default() };
        assert!(matches!(mild_esc.tick(&mild, 0.0, &opts), EscapeTick::Nominal));
    }

    #[test]
    fn hot_sunlit_hull_damaged_ship_never_stalls_in_escape() {
        let opts = RunOptions { auto_escape: true, ..RunOptions::default() };
        let snap = crate::safety::snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self", "position": [100_000.0, 0.0, 0.0], "speed": 0.0}),
            &json!({"external": 650.0, "internal": 505.0, "overheat_at": 500.0}),
            &json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 1_000.0, "hull_damage": 120.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": 800.0}),
            &json!({"ships": []}),
            &opts.limits,
        );
        let ws = snap.to_world_state(&[]);
        let world = ArbiterWorld {
            tick: 10,
            now_ms: 10_000,
            snap,
            ws,
            chain_state: ChainState::Open {
                contact: SafetyContact::Cover,
                plan: None,
                reason: "in sunlight".into(),
            },
            industry: Default::default(),
            fitted_leap_id: None,
            fitted_weapon_id: None,
            fitted_weapon_range_m: 0.0,
            fitted_weapon_aimed: false,
            has_cast_gear: false,
            craft_held_reason: None,
            ship_is_busy: false,
            active_duel_assessment: None,
            active_feral_fight: None,
            feral_must_escape: false,
        };
        let mut esc = EscapeMode {
            active: true,
            rests_here: true,
            ..EscapeMode::default()
        };
        // With Thermal Salves aboard, tick 1 wraps a salve first, then tick 2 resolves cleanly so shade orders can fly.
        let tick1 = esc.tick(&world, 0.0, &opts);
        assert!(
            matches!(
                &tick1,
                EscapeTick::Active { proposals, .. }
                    if proposals.iter().any(|p| matches!(&p.command, ShipCommand::UseConsumable { type_name } if type_name == "Thermal Salve"))
            ),
            "expected Thermal Salve wrap on tick 1 when salves are aboard, got: {tick1:?}"
        );
        let mut cooled_world = world.clone();
        cooled_world.ws.heat_immune = true;
        cooled_world.now_ms = 11_000;
        let tick2 = esc.tick(&cooled_world, 0.0, &opts);
        assert!(
            matches!(tick2, EscapeTick::Resolved { .. }),
            "hot sunlit hull-damaged ship must resolve after wrapping salve so shade orders can fly, got: {tick2:?}"
        );

        // With 0 Thermal Salves aboard, resolves immediately on tick 1.
        let mut dry_world = world;
        dry_world.ws.thermal_salves = 0;
        let mut esc_dry = EscapeMode { active: true, rests_here: true, ..EscapeMode::default() };
        let tick_dry = esc_dry.tick(&dry_world, 0.0, &opts);
        assert!(
            matches!(tick_dry, EscapeTick::Resolved { .. }),
            "hot sunlit hull-damaged ship with no salves must resolve immediately, got: {tick_dry:?}"
        );
    }

    #[tokio::test]
    async fn collect_craft_handles_construction_deliver_only_for_section_recipes() {
        let opts = RunOptions {
            poll_interval: std::time::Duration::ZERO,
            ..RunOptions::default()
        };
        let snap = crate::safety::snapshot_from_values(
            &json!({"in_space": true, "ball_id": "self", "position": [0.0, 0.0, 0.0], "speed": 0.0}),
            &json!({"external": 2.7, "internal": 280.0, "overheat_at": 500.0}),
            &json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 1_000.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": 800.0}),
            &json!({"ships": []}),
            &opts.limits,
        );
        let ws = snap.to_world_state(&[]);
        let mut world = ArbiterWorld {
            tick: 1,
            now_ms: 1_000,
            snap,
            ws,
            chain_state: ChainState::Open {
                contact: SafetyContact::Cover,
                plan: None,
                reason: String::new(),
            },
            industry: parse_industry_slots(&json!({"modules": [
                {"module_id": 11, "name": "Emergency Printer", "online": true, "job": {"recipe_id": 292, "state": "ready"}}
            ]})),
            fitted_leap_id: None,
            fitted_weapon_id: None,
            fitted_weapon_range_m: 0.0,
            fitted_weapon_aimed: false,
            has_cast_gear: false,
            craft_held_reason: None,
            ship_is_busy: false,
            active_duel_assessment: None,
            active_feral_fight: None,
            feral_must_escape: false,
        };

        // 1. Sequence [craft(r292), deliver_section]: an unstarted craft must NOT hand off a
        //    pre-existing ready section (it must clear it first), whereas once this craft step has
        //    started its own job (batch_started = true) it proposes CollectMode::HandoffSection.
        let seq_json = json!([
            {"do": "craft", "module": "Emergency Printer", "recipe_id": 292, "runs": 1},
            {"do": "deliver_section", "module": "Emergency Printer"}
        ])
        .to_string();
        let mut seq_goal =
            mission_to_active_goal("sec-seq", 2, "sha", &crate::step::parse_mission_str(&seq_json).unwrap())
                .unwrap();
        let unstarted_tick = tick_goal_kind("sec-seq", 2, &mut seq_goal.goal, &world);
        assert!(
            matches!(
                &unstarted_tick,
                GoalTick::Propose(ps)
                    if matches!(
                        &ps[0].command,
                        ShipCommand::CollectCraft {
                            recipe_id: 292,
                            collect_mode: CollectMode::DeliverSection,
                            ..
                        }
                    )
            ),
            "unstarted craft must not hand off pre-existing ready section, got: {unstarted_tick:?}"
        );
        if let Some(GoalKind::CraftOrder { batch_started, .. }) = craft_order(&mut seq_goal) {
            *batch_started = true;
        }
        let tick = tick_goal_kind("sec-seq", 2, &mut seq_goal.goal, &world);
        assert!(
            matches!(
                &tick,
                GoalTick::Propose(ps)
                    if matches!(
                        &ps[0].command,
                        ShipCommand::CollectCraft {
                            recipe_id: 292,
                            collect_mode: CollectMode::HandoffSection,
                            ..
                        }
                    )
            ),
            "started craft followed by deliver_section must propose HandoffSection, got: {tick:?}"
        );

        // 2. Bare craft(r292) proposes CollectMode::DeliverSection and auto-runs deliver_section on
        //    CreationError_ConstructionDeliverOnly.
        let bare_json = json!([
            {"do": "craft", "module": "Emergency Printer", "recipe_id": 292, "runs": 1}
        ])
        .to_string();
        let mut bare_goal =
            mission_to_active_goal("sec-bare", 2, "sha", &crate::step::parse_mission_str(&bare_json).unwrap())
                .unwrap();
        let bare_tick = tick_goal_kind("sec-bare", 2, &mut bare_goal.goal, &world);
        let deliver_cmd = match bare_tick {
            GoalTick::Propose(ps) => {
                assert!(matches!(
                    ps[0].command,
                    ShipCommand::CollectCraft { collect_mode: CollectMode::DeliverSection, .. }
                ));
                ps[0].command.clone()
            }
            other => panic!("expected CollectCraft DeliverSection proposal, got {other:?}"),
        };

        let mut client = MockClient::new();
        client.set_default("list_abilities", json!({"modules": []}));
        client.set_default("get_ship_state", json!({"in_space": true, "position": [0.0, 0.0, 0.0], "speed": 0.0}));
        client.set_default("get_temperature", json!({"external": 2.7, "internal": 280.0, "overheat_at": 500.0}));
        client.set_default("get_shell_status", json!({"shell_points": 0.0, "shell_points_cap": 100.0}));
        client.set_default("get_vitals", json!({"hull_hp": 1000.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0}));
        client.set_default("list_ships", json!({"ships": []}));
        client.set_default("list_modules", json!({"modules": [{"module_id": 11, "name": "Emergency Printer", "type_name": "Emergency Printer", "online": true}]}));
        client.push_error(
            "collect_output",
            gmind_client::GameError::new(-32000, "game_error", "CreationError_ConstructionDeliverOnly"),
        );
        client.push_reply("list_sections", json!({"sections": [{"section_id": 100, "root": true}]}));
        client.set_default(
            "list_deliver_ports",
            json!({"ports": [{"port": [100, 1], "fits": [{"item_connector": 0, "rotation": 0}]}]}),
        );
        client.set_default("deliver_section", json!({"delivered": true}));
        client.set_default(
            "list_sections",
            json!({"sections": [{"section_id": 100, "root": true}, {"section_id": 200, "root": false}]}),
        );
        let delivered = execute_arbiter_command(&mut client, &world, &deliver_cmd, 0.0, &opts)
            .await
            .unwrap();
        assert_eq!(delivered["new_section_id"], 200);
        assert!(client.history().iter().any(|c| c.command == "deliver_section"));

        // 3. HandoffSection returns Ok({"deliver_only": true}) without calling deliver_section.
        let mut handoff_client = MockClient::new();
        handoff_client.push_error(
            "collect_output",
            gmind_client::GameError::new(-32000, "game_error", "CreationError_ConstructionDeliverOnly"),
        );
        let handoff_cmd = ShipCommand::CollectCraft {
            machine_key: "type:emergency printer".into(),
            recipe_id: 292,
            fit: false,
            collect_mode: CollectMode::HandoffSection,
        };
        let handed = execute_arbiter_command(&mut handoff_client, &world, &handoff_cmd, 0.0, &opts)
            .await
            .unwrap();
        assert_eq!(handed["deliver_only"], true);
        assert!(handoff_client.history().iter().all(|c| c.command != "deliver_section"));

        // 4. Standard (internal jobs) surfaces CreationError_ConstructionDeliverOnly unchanged.
        let mut refuse_client = MockClient::new();
        refuse_client.push_error(
            "collect_output",
            gmind_client::GameError::new(-32000, "game_error", "CreationError_ConstructionDeliverOnly"),
        );
        let refuse_cmd = ShipCommand::CollectCraft {
            machine_key: "type:emergency printer".into(),
            recipe_id: 292,
            fit: false,
            collect_mode: CollectMode::Standard,
        };
        world.now_ms = 2_000;
        let err = execute_arbiter_command(&mut refuse_client, &world, &refuse_cmd, 0.0, &opts)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("CreationError_ConstructionDeliverOnly"), "{err}");

        // 5. craft followed by install { from_module } on the same machine skips collect_output
        //    (CollectMode::LeaveInMachine) ONLY once this craft step started the job itself.
        //    A pre-existing ready job of the SAME recipe_id before start_job must NOT be skipped
        //    or counted as this step's own batch.
        let mut asm_world = world.clone();
        asm_world.industry = parse_industry_slots(&json!({"modules": [
            {"module_id": 22, "name": "Emergency Assembler", "online": true, "job": {"recipe_id": 233, "state": "ready"}}
        ]}));
        let hold_json = json!([
            {"do": "craft", "module": "Emergency Assembler", "recipe_id": 233, "runs": 1},
            {"do": "install", "from_module": "Emergency Assembler"}
        ])
        .to_string();
        let mut hold_goal =
            mission_to_active_goal("hold-seq", 2, "sha", &crate::step::parse_mission_str(&hold_json).unwrap())
                .unwrap();
        let unstarted_hold_tick = tick_goal_kind("hold-seq", 2, &mut hold_goal.goal, &asm_world);
        assert!(
            matches!(
                &unstarted_hold_tick,
                GoalTick::Propose(ps)
                    if matches!(
                        &ps[0].command,
                        ShipCommand::CollectCraft {
                            recipe_id: 233,
                            collect_mode: CollectMode::DeliverSection,
                            ..
                        }
                    )
            ),
            "unstarted craft must NOT adopt a pre-existing ready job of the same recipe_id, got: {unstarted_hold_tick:?}"
        );
        // Even if book_craft sees left_in_machine=true for an unstarted CraftOrder, it must not count a batch.
        let mut unstarted_st = ArbiterState { goals: vec![hold_goal.clone()], ..ArbiterState::default() };
        let fake_leave = CommandProposal {
            priority: 2,
            goal_id: "hold-seq".into(),
            resource: asm_world.find_printer("type:emergency assembler").unwrap().resource(),
            command: ShipCommand::CollectCraft {
                machine_key: "id:22".into(),
                recipe_id: 233,
                fit: false,
                collect_mode: CollectMode::LeaveInMachine,
            },
            reason: "test".into(),
        };
        book_craft(&mut unstarted_st, &mut asm_world.industry, &fake_leave, &json!({"left_in_machine": true}), &opts);
        assert!(
            matches!(
                craft_order(&mut unstarted_st.goals[0]),
                Some(GoalKind::CraftOrder { completed_batches: 0, batch_started: false, .. })
            ),
            "book_craft must never count a batch for an unstarted craft step: {:?}",
            unstarted_st.goals[0]
        );

        // Once this craft step started its own batch, it uses LeaveInMachine and advances to install.
        if let Some(GoalKind::CraftOrder { batch_started, active_slot_key, .. }) =
            craft_order(&mut hold_goal)
        {
            *batch_started = true;
            *active_slot_key = Some("id:22".into());
        }
        let hold_tick = tick_goal_kind("hold-seq", 2, &mut hold_goal.goal, &asm_world);
        let leave_prop = match hold_tick {
            GoalTick::Propose(ps) => {
                assert!(matches!(
                    ps[0].command,
                    ShipCommand::CollectCraft {
                        recipe_id: 233,
                        collect_mode: CollectMode::LeaveInMachine,
                        ..
                    }
                ));
                ps[0].clone()
            }
            other => panic!("expected CollectCraft LeaveInMachine proposal, got {other:?}"),
        };
        let mut no_collect_client = MockClient::new();
        let left = execute_arbiter_command(&mut no_collect_client, &asm_world, &leave_prop.command, 0.0, &opts)
            .await
            .unwrap();
        assert_eq!(left["left_in_machine"], true);
        assert!(
            no_collect_client.history().is_empty(),
            "LeaveInMachine must issue zero collect_output calls"
        );
        let mut st = ArbiterState { goals: vec![hold_goal], ..ArbiterState::default() };
        book_craft(&mut st, &mut asm_world.industry, &leave_prop, &left, &opts);
        assert_eq!(
            asm_world.find_printer("type:emergency assembler").unwrap().state,
            IndustryJobState::Ready,
            "slot must stay Ready for the following install from_module step"
        );
        let next_tick = tick_goal_kind("hold-seq", 2, &mut st.goals[0].goal, &asm_world);
        assert!(
            matches!(
                &next_tick,
                GoalTick::Propose(ps)
                    if matches!(&ps[0].command, ShipCommand::ExecuteStep { step, .. } if matches!(step.as_ref(), Step::Install { from_module: Some(_), .. }))
            ),
            "sequence must advance straight to install from_module, got: {next_tick:?}"
        );

        // 6. If an unrelated stale job (recipe 99) is Ready in the machine before craft(233) even
        //    started, CollectCraft must NOT skip collect_output (must clear recipe 99 first).
        let mut stale_world = world.clone();
        stale_world.industry = parse_industry_slots(&json!({"modules": [
            {"module_id": 22, "name": "Emergency Assembler", "online": true, "job": {"recipe_id": 99, "state": "ready"}}
        ]}));
        let mut stale_goal =
            mission_to_active_goal("hold-stale", 2, "sha", &crate::step::parse_mission_str(&hold_json).unwrap())
                .unwrap();
        let stale_tick = tick_goal_kind("hold-stale", 2, &mut stale_goal.goal, &stale_world);
        assert!(
            matches!(
                &stale_tick,
                GoalTick::Propose(ps)
                    if matches!(
                        &ps[0].command,
                        ShipCommand::CollectCraft {
                            recipe_id: 99,
                            collect_mode: CollectMode::DeliverSection,
                            ..
                        }
                    )
            ),
            "unrelated stale ready job must still be collected first, got: {stale_tick:?}"
        );

        // 7. finish_orders { jettison_uncollectable: true } ejects an uncollectable oversized
        //    finished output via jettison_industry_items to unblock the printer.
        let finish_json = r#"[{"do": "finish_orders", "jettison_uncollectable": true}]"#;
        let mut finish_goal =
            mission_to_active_goal("unblock", 2, "sha", &crate::step::parse_mission_str(finish_json).unwrap())
                .unwrap();
        let finish_tick = tick_goal_kind("unblock", 2, &mut finish_goal.goal, &asm_world);
        let unblock_prop = match finish_tick {
            GoalTick::Propose(ps) => {
                assert!(matches!(
                    ps[0].command,
                    ShipCommand::CollectCraft {
                        collect_mode: CollectMode::JettisonUncollectable,
                        ..
                    }
                ));
                ps[0].clone()
            }
            other => panic!("expected CollectCraft JettisonUncollectable, got {other:?}"),
        };
        let mut unblock_client = MockClient::new();
        unblock_client.push_error(
            "collect_output",
            gmind_client::GameError::new(
                -32000,
                "game_error",
                "DigitalChemistryJobError_DestinationFull: free 123.375, required 384",
            ),
        );
        unblock_client.set_default(
            "list_cargo",
            json!({
                "containers": [{"container_id": 1, "name": "Cargo Hold", "capacity": 349.8, "free": 123.375, "dedicated": false}],
                "items": []
            }),
        );
        unblock_client.set_default("jettison_industry_items", json!({"can_id": 99001}));
        let ejected = execute_arbiter_command(&mut unblock_client, &asm_world, &unblock_prop.command, 0.0, &opts)
            .await
            .unwrap();
        assert_eq!(ejected["can_id"], 99001);
        assert!(
            unblock_client
                .history()
                .iter()
                .any(|c| c.command == "jettison_industry_items" && c.arguments == json!({"module_id": 22}))
        );

        // 8. finish_orders without jettison_uncollectable skips an oversized uncollectable machine
        //    and proceeds to collect the remaining ready machine instead of failing the step.
        let mut two_world = asm_world.clone();
        two_world.industry.insert(
            "Emergency Printer".into(),
            IndustrySlot {
                module_id: json!(11),
                type_name: "Emergency Printer".into(),
                state: IndustryJobState::Ready,
                recipe_id: Some(9),
                is_refiner: false,
                online: true,
                started_by_you: true,
                job_product: None,
            },
        );
        let mut state = ArbiterState::default();
        let finish_plain =
            mission_to_active_goal("collect-all", 2, "sha2", &crate::step::parse_mission_str(r#"[{"do": "finish_orders"}]"#).unwrap())
                .unwrap();
        state.goals.push(finish_plain);
        let oversized_err = format!(
            "{}: finished job on module 22 requires 384.0 m3, larger than largest cargo container (349.8 m3)",
            crate::exec::craft::CRAFT_OUTPUT_TOO_LARGE_PREFIX
        );
        assert!(skip_oversized_finish_orders(
            &mut state,
            &two_world.industry,
            "collect-all",
            "id:22",
            &oversized_err,
            &opts
        ));
        let next_tick = tick_goal_kind("collect-all", 2, &mut state.goals[0].goal, &two_world);
        match next_tick {
            GoalTick::Propose(ps) => {
                assert!(
                    matches!(
                        &ps[0].command,
                        ShipCommand::CollectCraft { machine_key, .. } if machine_key == "Emergency Printer"
                    ),
                    "must skip oversized Emergency Assembler and collect Emergency Printer, got {ps:?}"
                );
            }
            other => panic!("expected CollectCraft on Emergency Printer, got {other:?}"),
        }
        // Once Emergency Printer finishes (becomes Idle), finish_orders completes cleanly despite
        // the skipped oversized job on Emergency Assembler.
        two_world.industry.get_mut("Emergency Printer").unwrap().state = IndustryJobState::Idle;
        assert_eq!(
            tick_goal_kind("collect-all", 2, &mut state.goals[0].goal, &two_world),
            GoalTick::Done
        );
    }

    #[test]
    fn finish_orders_skips_other_character_ready_job_and_advances() {
        let mut world = world_of(ship_at_rest());
        world.industry = parse_industry_slots(&json!({
            "modules": [
                {
                    "module_id": 101,
                    "name": "Printer",
                    "online": true,
                    "job": {
                        "state": "ready",
                        "recipe_id": 10,
                        "started_by_you": false,
                        "makes": [{"type_name": "Other Part", "quantity": 1.0}]
                    }
                },
                {
                    "module_id": 102,
                    "name": "Printer",
                    "online": true,
                    "job": {
                        "state": "ready",
                        "recipe_id": 11,
                        "started_by_you": true,
                        "makes": [{"type_name": "Own Part", "quantity": 1.0}]
                    }
                }
            ]
        }));
        let steps = crate::step::parse_mission_str(
            r#"[{"do": "finish_orders"}, {"do": "undock"}]"#,
        )
        .unwrap();
        let mut state = ArbiterState::default();
        state
            .goals
            .push(mission_to_active_goal("collect-own", 2, "sha", &steps).unwrap());

        let (log, mut rx) = crate::telemetry::test_paused_writer(256);
        let opts = RunOptions { log: Some(log), ..RunOptions::default() };

        let prev1 = state.goals[0].steps_done();
        let tick1 = state.goals[0].tick(&world);
        log_other_character_finish_orders(&mut state.goals[0], prev1, &world, &opts);
        let GoalTick::Propose(orders1) = tick1 else {
            panic!("expected CollectCraft for our own job, got {tick1:?}");
        };
        assert_eq!(orders1.len(), 1);
        assert!(matches!(
            &orders1[0].command,
            ShipCommand::CollectCraft { machine_key, recipe_id: 11, .. }
                if machine_key == "id:102" || machine_key == "type:printer"
        ));

        book_craft(&mut state, &mut world.industry, &orders1[0], &json!({}), &opts);

        let prev2 = state.goals[0].steps_done();
        let tick2 = state.goals[0].tick(&world);
        // Logging again while the same other-character job is present does not emit a duplicate.
        log_other_character_finish_orders(&mut state.goals[0], prev2, &world, &opts);
        let GoalTick::Propose(orders2) = tick2 else {
            panic!("expected next step (undock) after own job collected, got {tick2:?}");
        };
        assert!(
            matches!(
                &orders2[0].command,
                ShipCommand::ExecuteStep { step, .. } if matches!(step.as_ref(), Step::Undock {})
            ),
            "expected undock step, got {orders2:?}"
        );

        let logged: Vec<_> = rx
            .drain()
            .into_iter()
            .filter(|(k, n, _)| k == "decision" && n == "finish_orders_skipped_other")
            .collect();
        assert_eq!(logged.len(), 1, "expected exactly one skip log, got {logged:?}");
        assert_eq!(logged[0].2["payload"]["machine"], json!("id:101"));
        assert_eq!(logged[0].2["payload"]["product"], json!("Other Part"));
    }

    #[test]
    fn finish_orders_does_not_wait_for_other_character_running_job_and_advances() {
        let mut world = world_of(ship_at_rest());
        world.industry = parse_industry_slots(&json!({
            "modules": [
                {
                    "module_id": 201,
                    "name": "Printer",
                    "online": true,
                    "job": {
                        "state": "running",
                        "recipe_id": 20,
                        "started_by_you": false,
                        "makes": [{"type_name": "Running Part", "quantity": 1.0}]
                    }
                },
                {
                    "module_id": 202,
                    "name": "Printer",
                    "online": true,
                    "job": {
                        "state": "ready",
                        "recipe_id": 21,
                        "makes": [{"type_name": "Own Part", "quantity": 1.0}]
                    }
                }
            ]
        }));
        let steps = crate::step::parse_mission_str(
            r#"[{"do": "finish_orders"}, {"do": "undock"}]"#,
        )
        .unwrap();
        let mut state = ArbiterState::default();
        state
            .goals
            .push(mission_to_active_goal("collect-own-running", 2, "sha", &steps).unwrap());

        let (log, mut rx) = crate::telemetry::test_paused_writer(256);
        let opts = RunOptions { log: Some(log), ..RunOptions::default() };

        let prev1 = state.goals[0].steps_done();
        let tick1 = state.goals[0].tick(&world);
        log_other_character_finish_orders(&mut state.goals[0], prev1, &world, &opts);
        let GoalTick::Propose(orders1) = tick1 else {
            panic!("expected CollectCraft for our own job (missing started_by_you), got {tick1:?}");
        };
        assert_eq!(orders1.len(), 1);
        assert!(matches!(
            &orders1[0].command,
            ShipCommand::CollectCraft { recipe_id: 21, .. }
        ));

        book_craft(&mut state, &mut world.industry, &orders1[0], &json!({}), &opts);
        let prev2 = state.goals[0].steps_done();
        let tick2 = state.goals[0].tick(&world);
        log_other_character_finish_orders(&mut state.goals[0], prev2, &world, &opts);
        let GoalTick::Propose(orders2) = tick2 else {
            panic!("expected next step (undock) without waiting for other character's running job, got {tick2:?}");
        };
        assert!(
            matches!(
                &orders2[0].command,
                ShipCommand::ExecuteStep { step, .. } if matches!(step.as_ref(), Step::Undock {})
            ),
            "expected undock step, got {orders2:?}"
        );

        let logged: Vec<_> = rx
            .drain()
            .into_iter()
            .filter(|(k, n, _)| k == "decision" && n == "finish_orders_skipped_other")
            .collect();
        assert_eq!(logged.len(), 1, "expected exactly one skip log, got {logged:?}");
        assert_eq!(logged[0].2["payload"]["machine"], json!("id:201"));
        assert_eq!(logged[0].2["payload"]["product"], json!("Running Part"));
    }

    #[test]
    fn finish_orders_after_completed_step_in_sequence_logs_other_character_job_in_same_tick() {
        let mut world = world_of(ship_at_rest());
        world.industry = parse_industry_slots(&json!({
            "modules": [
                {
                    "module_id": 251,
                    "name": "Printer",
                    "online": true,
                    "job": {
                        "state": "ready",
                        "recipe_id": 25,
                        "started_by_you": false,
                        "makes": [{"type_name": "Other Part", "quantity": 1.0}]
                    }
                }
            ]
        }));
        let steps = crate::step::parse_mission_str(
            r#"[{"do": "wait", "seconds": 0}, {"do": "finish_orders"}, {"do": "undock"}]"#,
        )
        .unwrap();
        let mut goal = mission_to_active_goal("seq-finish", 2, "sha", &steps).unwrap();

        let (log, mut rx) = crate::telemetry::test_paused_writer(256);
        let opts = RunOptions { log: Some(log), ..RunOptions::default() };

        // Step 0 (wait 0s) and step 1 (finish_orders with only another character's job) both
        // complete in a single tick, advancing cursor from 0 to 2 (undock).
        let previous = goal.steps_done();
        assert_eq!(previous, 0);
        let tick = goal.tick(&world);
        log_other_character_finish_orders(&mut goal, previous, &world, &opts);

        assert_eq!(goal.steps_done(), 2);
        let GoalTick::Propose(orders) = tick else {
            panic!("expected undock proposal after wait + finish_orders, got {tick:?}");
        };
        assert!(matches!(
            &orders[0].command,
            ShipCommand::ExecuteStep { step, .. } if matches!(step.as_ref(), Step::Undock {})
        ));

        let logged: Vec<_> = rx
            .drain()
            .into_iter()
            .filter(|(k, n, _)| k == "decision" && n == "finish_orders_skipped_other")
            .collect();
        assert_eq!(logged.len(), 1, "expected exactly one skip log, got {logged:?}");
        assert_eq!(logged[0].2["payload"]["machine"], json!("id:251"));
        assert_eq!(logged[0].2["payload"]["product"], json!("Other Part"));
    }

    #[test]
    fn craft_picks_free_machine_and_refuses_other_character_finished_job() {
        let steps = crate::step::parse_mission_str(
            r#"[{"do": "craft", "module": "Printer", "recipe_id": 30, "runs": 1}]"#,
        )
        .unwrap();

        // Two Printers: one holds another character's finished job, one is Idle -> picks Idle.
        let mut two = world_of(ship_at_rest());
        two.industry = parse_industry_slots(&json!({
            "modules": [
                {
                    "module_id": 301,
                    "name": "Printer",
                    "online": true,
                    "job": {
                        "state": "ready",
                        "recipe_id": 99,
                        "started_by_you": false,
                        "makes": [{"type_name": "Other Part", "quantity": 1.0}]
                    }
                },
                {
                    "module_id": 302,
                    "name": "Printer",
                    "online": true,
                    "job": null
                }
            ]
        }));
        let mut goal_two = mission_to_active_goal("print-two", 2, "sha", &steps).unwrap();
        let GoalTick::Propose(orders) = goal_two.tick(&two) else {
            panic!("expected StartCraft on free Printer");
        };
        assert!(matches!(
            &orders[0].command,
            ShipCommand::StartCraft { machine_key, recipe_id: 30, .. } if machine_key == "id:302"
        ));

        // Only one Printer and it holds another character's finished job -> refused with reason.
        let mut one = world_of(ship_at_rest());
        one.industry = parse_industry_slots(&json!({
            "modules": [
                {
                    "module_id": 301,
                    "name": "Printer",
                    "online": true,
                    "job": {
                        "state": "ready",
                        "recipe_id": 99,
                        "started_by_you": false,
                        "makes": [{"type_name": "Other Part", "quantity": 1.0}]
                    }
                }
            ]
        }));
        let mut goal_one = mission_to_active_goal("print-one", 2, "sha", &steps).unwrap();
        let tick = goal_one.tick(&one);
        match tick {
            GoalTick::Failed(why) => {
                assert!(
                    why.contains("another character") && why.contains("Other Part"),
                    "refusal must explain why: {why}"
                );
            }
            other => panic!("expected Failed refusal for other-character finished job, got {other:?}"),
        }
    }

    #[test]
    fn sublight_shade_escape_stays_latched_past_15s_while_closing_and_stalls_into_blacklist() {
        let shade_a = [5_500.0, 0.0, 0.0];
        let shade_b = [5_700.0, 400.0, 0.0];
        let make_world = |pos: Vec3, speed: f64, now_ms: u64, dest: Vec3| {
            let mut world = hot_world();
            world.tick = (now_ms / 1_000).max(1);
            world.now_ms = now_ms;
            world.has_cast_gear = false;
            world.fitted_leap_id = None;
            world.snap.position = Some(pos);
            world.snap.speed = speed;
            world.snap.external_k = 666.0;
            world.snap.internal_k = 505.0;
            world.snap.overheat_at_k = 500.0;
            world.ws.pos = pos;
            world.ws.atlas_shades = vec![shade_a, shade_b];
            world.chain_state = ChainState::Closed {
                best_backup: BackupPlan {
                    primitive: BackupPrimitive::Shade {
                        occluder_ball_id: "atlas-shade".into(),
                        point: dest,
                        use_leap: false,
                        from_atlas_fallback: true,
                        in_kill_zone: false,
                        despawnable: false,
                        undock_first: false,
                    },
                    use_thermal_salve: false,
                    recharge_to_mj: None,
                    outcome: ghost_world::safety_filter::RolloutOutcome {
                        survived_to_safe: true,
                        arrives_alive: true,
                        survival_time_s: 300.0,
                        is_hold: false,
                        new_shell_injuries: 0.0,
                        hull_lost_frac: 0.0,
                        salves_used: 0,
                        time_to_safe_s: 120.0,
                        peak_heat_grace: 0.0,
                        peak_internal_k: 490.0,
                        end_cap_mj: 80.0,
                        certified: true,
                        in_kill_zone: false,
                        from_atlas_fallback: true,
                    },
                },
                reason: "atlas shade".into(),
            };
            world
        };

        let mut esc = EscapeMode::default();
        let opts = RunOptions::default();

        // Tick at t=0: latches shade_a (5,500 m away) and emits one FlyToPoint.
        let w0 = make_world([0.0, 0.0, 0.0], 0.0, 1_000, shade_a);
        match esc.tick(&w0, 0.0, &opts) {
            EscapeTick::Active { proposals, .. } => {
                assert!(
                    proposals.iter().any(|p| matches!(p.command, ShipCommand::FlyToPoint { point, activate_leap: false, into_shade: true, .. } if point == shade_a)),
                    "expected initial sublight FlyToPoint to shade_a, got {proposals:?}"
                );
            }
            other => panic!("expected Active, got {other:?}"),
        }

        // At t=20 s and t=40 s, ship is cruising at 45 m/s closing on shade_a even though backup
        // proposes shade_b: latch MUST hold shade_a and NOT flip or spam fly_to.
        for (now_ms, x) in [(21_000, 900.0), (41_000, 1_800.0), (61_000, 2_700.0)] {
            let w = make_world([x, 0.0, 0.0], 45.0, now_ms, shade_b);
            match esc.tick(&w, 0.0, &opts) {
                EscapeTick::Active { proposals, .. } => {
                    assert!(
                        !proposals.iter().any(|p| matches!(p.command, ShipCommand::FlyToPoint { .. })),
                        "at {now_ms} ms while closing on shade_a, must not re-issue or flip: {proposals:?}"
                    );
                    assert_eq!(esc.last_escape_fly.map(|(p, _)| p), Some(shade_a));
                    assert!(esc.stalled_shade_point.is_none());
                }
                other => panic!("expected Active, got {other:?}"),
            }
        }

        // A planned way round a wall leads away from the shade for longer than that, and only the way left counts.
        let mut led = esc.clone();
        led.follow_route(9_000.0, 61_000);
        for (now_ms, x, left_m) in [(81_000, 1_800.0, 8_100.0), (101_000, 900.0, 7_200.0), (121_000, 0.0, 6_300.0)] {
            led.route_left_m = Some(left_m);
            led.tick(&make_world([x, 0.0, 0.0], 45.0, now_ms, shade_b), 0.0, &opts);
            assert_eq!((led.last_escape_fly.map(|(p, _)| p), led.stalled_shade_point), (Some(shade_a), None));
        }
        led.tick(&make_world([0.0, 0.0, 0.0], 0.0, 152_000, shade_b), 0.0, &opts);
        assert_eq!(led.take_stalled_shade_point(), Some(shade_a));

        // Ship hits a wall at x=2,700 m and fails to close >= 50 m for 30 s (61 s -> 92 s):
        // EscapeMode records stalled_shade_point = Some(shade_a) and switches to shade_b.
        // Tick at 1 Hz so 3 s low-speed re-issues also exercise that re-issuing `fly_to` does not
        // reset the stall deadline.
        let mut live_stuck = esc.clone();
        let mut stalled_at_ms = None;
        for now_ms in (62_000..=92_000).step_by(1_000) {
            let w_stuck = make_world([2_700.0, 0.0, 0.0], 0.0, now_ms, shade_b);
            if let EscapeTick::Active { proposals, .. } = live_stuck.tick(&w_stuck, 0.0, &opts)
                && let Some(pt) = live_stuck.take_stalled_shade_point()
            {
                assert_eq!(pt, shade_a);
                assert!(
                    proposals.iter().any(|p| matches!(p.command, ShipCommand::FlyToPoint { point, .. } if point == shade_b)),
                    "at {now_ms} ms after shade_a stalls for 30 s, must move on to shade_b, got {proposals:?}"
                );
                stalled_at_ms = Some(now_ms);
                break;
            }
        }
        assert_eq!(stalled_at_ms, Some(91_000), "1 Hz low-speed re-issues must not prevent 30 s stall detection");

        let w_stuck = make_world([2_700.0, 0.0, 0.0], 0.0, 92_000, shade_b);
        match esc.tick(&w_stuck, 0.0, &opts) {
            EscapeTick::Active { proposals, .. } => {
                assert_eq!(esc.take_stalled_shade_point(), Some(shade_a));
                assert!(
                    proposals.iter().any(|p| matches!(p.command, ShipCommand::FlyToPoint { point, .. } if point == shade_b)),
                    "after shade_a stalls for 30 s, must move on to shade_b, got {proposals:?}"
                );
            }
            other => panic!("expected Active, got {other:?}"),
        }
    }

    #[test]
    fn permanent_leap_refusal_resolves_non_combat_company_escape_and_indoors_blocks_escape_leap() {
        let mut world = hot_world();
        world.snap.external_k = 2.7;
        world.snap.internal_k = 40.0;
        world.has_cast_gear = false;
        world.fitted_leap_id = Some(json!(102));
        world.ws.ship_params.has_online_leap = true;
        world.ws.cap_mj = 200.0;
        world.chain_state = ChainState::Open {
            contact: SafetyContact::Company,
            plan: Some(BackupPlan {
                primitive: BackupPrimitive::Shade {
                    occluder_ball_id: "far-rock".into(),
                    point: [62_000.0, 0.0, 0.0],
                    use_leap: true,
                    from_atlas_fallback: false,
                    in_kill_zone: false,
                    despawnable: false,
                    undock_first: false,
                },
                use_thermal_salve: false,
                recharge_to_mj: None,
                outcome: ghost_world::safety_filter::RolloutOutcome {
                    survived_to_safe: true,
                    arrives_alive: true,
                    survival_time_s: 300.0,
                    is_hold: false,
                    new_shell_injuries: 0.0,
                    hull_lost_frac: 0.0,
                    salves_used: 0,
                    time_to_safe_s: 30.0,
                    peak_heat_grace: 0.0,
                    peak_internal_k: 80.0,
                    end_cap_mj: 150.0,
                    certified: true,
                    in_kill_zone: false,
                    from_atlas_fallback: false,
                },
            }),
            reason: "company".into(),
        };

        // 1. Indoors flag prevents firing a 62 km Leap inside an enclosing structure.
        let mut indoors_esc = EscapeMode { indoors: true, ..EscapeMode::default() };
        match indoors_esc.tick(&world, 0.0, &RunOptions::default()) {
            EscapeTick::Active { proposals, .. } => {
                assert!(
                    !proposals.iter().any(|p| matches!(p.command, ShipCommand::FlyToPoint { activate_leap: true, .. })),
                    "indoors escape must never propose activate_leap=true: {proposals:?}"
                );
            }
            other => panic!("expected Active, got {other:?}"),
        }

        // 2. Permanent Leap refusal (`LeapNeedsBooster`) resolves a non-combat Company escape
        //    instead of holding the ship for minutes.
        let mut esc = EscapeMode::default();
        assert!(matches!(esc.tick(&world, 0.0, &RunOptions::default()), EscapeTick::Active { .. }));
        esc.note_leap_unavailable(1_000);
        world.now_ms = 2_000;
        assert!(
            matches!(esc.tick(&world, 0.0, &RunOptions::default()), EscapeTick::Resolved { drop_foreground: false, .. }),
            "permanent Leap refusal on non-combat Company escape must resolve instead of looping"
        );
    }

    #[test]
    fn heat_escape_brakes_in_shade_once_cooled_instead_of_coasting_back_into_sunlight() {
        let opts = RunOptions::default();
        let mut snap = crate::safety::snapshot_from_values(
            &json!({"in_space": true, "solar_system_id": 42, "position": [5_000.0, 0.0, 0.0], "speed": 61.3, "speed_fraction": 1.0}),
            &json!({"external": 2.7, "internal": 10.0, "overheat_at": 500.0}),
            &json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
            &json!({"ships": []}),
            &SafetyLimits::default(),
        );
        let mut world = world_of(snap.clone());
        world.now_ms = 5_000;
        let mut esc = EscapeMode {
            active: true,
            from_heat: true,
            recoverable: true,
            last_escape_fly: Some(([50_000.0, 0.0, 0.0], 1_000)),
            ..EscapeMode::default()
        };
        match esc.tick(&world, 0.0, &opts) {
            EscapeTick::Active { proposals, contact_label, .. } => {
                assert_eq!(contact_label, "Cooldown");
                assert!(
                    proposals.iter().any(|p| matches!(p.command, ShipCommand::Stop)),
                    "cooled heat escape coasting inside shade must issue Stop: {proposals:?}"
                );
            }
            other => panic!("expected Active Cooldown with Stop, got {other:?}"),
        }
        assert!(esc.last_escape_fly.is_none());
        // Once stopped below AT_REST_MPS, resolves cleanly.
        snap.speed = 2.0;
        snap.throttle = Some(0.0);
        world = world_of(snap);
        world.now_ms = 8_000;
        assert!(matches!(esc.tick(&world, 0.0, &opts), EscapeTick::Resolved { .. }));
    }

    #[test]
    fn steppe_foundry_multi_machine_find_slot_and_craft_pinning() {
        let mut slots = HashMap::new();
        let mut add = |id: u64, ty: &str, state: IndustryJobState, recipe: Option<u64>| {
            slots.insert(
                format!("slot-{id}"),
                IndustrySlot {
                    module_id: json!(id),
                    type_name: ty.into(),
                    state,
                    recipe_id: recipe,
                    is_refiner: ty.contains("Processor"),
                    online: true,
                    started_by_you: true,
                    job_product: None,
                },
            );
        };
        // 2x Emergency Assembler (Idle), 6x Assembler (101 Running, 102..106 Idle),
        // 6x Emergency Printer (Idle), 2x Printer (301 Running, 302 Idle), 2x Matter Processor.
        add(201, "Emergency Assembler", IndustryJobState::Idle, None);
        add(202, "Emergency Assembler", IndustryJobState::Idle, None);
        add(101, "Assembler", IndustryJobState::Running, Some(50));
        for id in 102..=106 {
            add(id, "Assembler", IndustryJobState::Idle, None);
        }
        for id in 401..=406 {
            add(id, "Emergency Printer", IndustryJobState::Idle, None);
        }
        add(301, "Printer", IndustryJobState::Running, Some(60));
        add(302, "Printer", IndustryJobState::Idle, None);
        add(501, "Matter Processor", IndustryJobState::Idle, None);
        add(502, "Matter Processor", IndustryJobState::Idle, None);

        // Verify parse_industry_slots (which writes both "type:*" and "id:*" keys) still selects
        // idle Assembler 102 rather than an overwritten busy "type:assembler" entry.
        let parsed_slots = parse_industry_slots(&json!({
            "modules": [
                {"module_id": 201, "name": "Emergency Assembler", "job": null},
                {"module_id": 102, "name": "Assembler", "job": null},
                {"module_id": 101, "name": "Assembler", "job": {"state": "running", "recipe_id": 50}}
            ]
        }));
        assert_eq!(find_slot(&parsed_slots, "type:assembler").unwrap().module_id, json!(102));

        // Exact type match beats substring: "type:assembler" picks idle Assembler 102, never Emergency Assembler 201.
        assert_eq!(find_slot(&slots, "type:assembler").unwrap().module_id, json!(102));
        // "type:printer" picks idle Printer 302, never Emergency Printer 401.
        assert_eq!(find_slot(&slots, "type:printer").unwrap().module_id, json!(302));
        // Explicit "type:emergency assembler" picks 201.
        assert_eq!(find_slot(&slots, "type:emergency assembler").unwrap().module_id, json!(201));

        // Fan out 5 `leave: true` crafts across idle Assemblers 102..106 deterministically.
        let mut world = world_of(crate::safety::snapshot_from_values(
            &json!({"in_space": true, "solar_system_id": 1, "position": [0.0, 0.0, 0.0], "speed": 0.0}),
            &json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
            &json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 250.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
            &json!({"ships": []}),
            &SafetyLimits::default(),
        ));
        world.industry = slots.clone();
        let mut started_ids = Vec::new();
        for idx in 0..5 {
            let steps = crate::step::parse_mission_str(
                r#"[{"do": "craft", "module": {"type": "Assembler"}, "recipe_id": 99, "runs": 1, "leave": true}]"#,
            )
            .unwrap();
            let mut goal = mission_to_active_goal(&format!("fan-{idx}"), 2, "sha", &steps).unwrap();
            let GoalTick::Propose(props) = goal.tick(&world) else {
                panic!("expected StartCraft proposal on fan-{idx}");
            };
            let ShipCommand::StartCraft { ref machine_key, .. } = props[0].command else {
                panic!("expected StartCraft: {:?}", props[0].command);
            };
            started_ids.push(machine_key.clone());
            // Mark that exact slot Running in world.industry before the next craft.
            let mut st = ArbiterState::default();
            st.goals.push(goal);
            book_craft(&mut st, &mut world.industry, &props[0], &json!({"runs": 1}), &RunOptions::default());
        }
        assert_eq!(
            started_ids,
            vec!["id:102", "id:103", "id:104", "id:105", "id:106"],
            "leave: true crafts must fan out across all idle Assemblers deterministically"
        );

        // A `leave: false` craft pins its started machine (`active_slot_key = id:501`) so while
        // sibling Matter Processor 502 remains Idle, `book_jobs_gone` does NOT falsely mark 501 gone.
        let wait_steps = crate::step::parse_mission_str(
            r#"[{"do": "craft", "module": {"type": "Matter Processor"}, "recipe_id": 18, "runs": 1}]"#,
        )
        .unwrap();
        let mut wait_goal = mission_to_active_goal("proc-wait", 2, "sha", &wait_steps).unwrap();
        let GoalTick::Propose(props) = wait_goal.tick(&world) else {
            panic!("expected StartCraft on idle Matter Processor 501");
        };
        assert!(matches!(&props[0].command, ShipCommand::StartCraft { machine_key, .. } if machine_key == "id:501"));
        let mut st = ArbiterState::default();
        st.goals.push(wait_goal);
        book_craft(&mut st, &mut world.industry, &props[0], &json!({"runs": 1}), &RunOptions::default());
        // 501 is Running, 502 is still Idle: book_jobs_gone must NOT count the batch as gone, and
        // tick must report Blocked on id:501 (not start a second job on id:502).
        book_jobs_gone(&mut st, &world.industry, &RunOptions::default());
        assert!(matches!(st.goals[0].tick(&world), GoalTick::Blocked(ref r) if r.contains("id:501")));
    }

    #[test]
    fn docked_escape_undocks_before_flying_or_casting_and_clears_latch() {
        let shade_plan = |ws: &WorldState| {
            let mut plan = evaluate_backup_decision(ws).1.unwrap();
            plan.primitive = BackupPrimitive::Shade {
                occluder_ball_id: "rock-1".into(),
                point: [40_000.0, 0.0, 0.0],
                use_leap: true,
                from_atlas_fallback: false,
                in_kill_zone: false,
                despawnable: false,
                undock_first: ws.docked,
            };
            plan
        };
        let opts = RunOptions::default();

        // 1. Docked escape with a shade backup proposes Undock alone on HullMotion and leaves
        //    last_escape_fly empty, so the very next tick after undocking flies immediately
        //    without a 3-5 s debounce.
        let mut world = hot_world();
        world.ws.docked = true;
        world.ws.thermal_salves = 0;
        let best_backup = shade_plan(&world.ws);
        world.chain_state = ChainState::Closed { best_backup, reason: String::new() };
        let mut escape = EscapeMode::default();
        let EscapeTick::Active { proposals, .. } = escape.tick(&world, 0.0, &opts) else {
            panic!("expected active escape while docked in sun");
        };
        assert_eq!(
            proposals.iter().map(|p| &p.command).collect::<Vec<_>>(),
            vec![&ShipCommand::Undock],
            "docked escape must undock first without issuing FlyToPoint or EscapeCast: {proposals:?}"
        );
        assert!(escape.last_escape_fly.is_none(), "Undock tick must not latch last_escape_fly");

        world.ws.docked = false;
        world.now_ms += 1_000;
        let EscapeTick::Active { proposals, .. } = escape.tick(&world, 0.0, &opts) else {
            panic!("expected active escape after undock");
        };
        assert!(
            proposals.iter().any(|p| matches!(p.command, ShipCommand::FlyToPoint { .. })),
            "tick immediately after undock must fly without waiting out debounce: {proposals:?}"
        );

        // 2. Docked escape that wants to cast also undocks first instead of casting while docked.
        let mut cast_world = hot_world();
        cast_world.ws.docked = true;
        cast_world.has_cast_gear = true;
        cast_world.ws.fuel_kg = 500.0;
        cast_world.ws.occluders.clear();
        cast_world.chain_state = ChainState::Open {
            contact: SafetyContact::Heat,
            plan: None,
            reason: "hot in sun".into(),
        };
        let mut cast_escape = EscapeMode::default();
        let EscapeTick::Active { proposals, .. } = cast_escape.tick(&cast_world, 0.0, &opts) else {
            panic!("expected active cast escape while docked");
        };
        assert!(
            proposals.iter().any(|p| matches!(p.command, ShipCommand::Undock))
                && !proposals.iter().any(|p| matches!(p.command, ShipCommand::EscapeCast)),
            "docked escape must undock before issuing EscapeCast: {proposals:?}"
        );

        // 3. Active docking_mode cancels docking first without latching last_escape_fly.
        let mut approach_world = hot_world();
        approach_world.ws.docking_mode = true;
        approach_world.ws.thermal_salves = 0;
        let best_backup = shade_plan(&approach_world.ws);
        approach_world.chain_state = ChainState::Closed { best_backup, reason: String::new() };
        let mut approach_escape = EscapeMode::default();
        let EscapeTick::Active { proposals, .. } = approach_escape.tick(&approach_world, 0.0, &opts) else {
            panic!("expected active escape in docking_mode");
        };
        assert_eq!(
            proposals.iter().map(|p| &p.command).collect::<Vec<_>>(),
            vec![&ShipCommand::CancelDocking],
            "docking_mode escape must cancel docking first: {proposals:?}"
        );
        assert!(approach_escape.last_escape_fly.is_none());

        // 4. Docked with Hold-only backup (no shade and no cast gear) uses salve without undocking.
        let mut hold_world = hot_world();
        hold_world.ws.docked = true;
        hold_world.ws.thermal_salves = 1;
        let best_backup = evaluate_backup_decision(&hold_world.ws).1.unwrap();
        hold_world.chain_state = ChainState::Closed { best_backup, reason: String::new() };
        let mut hold_escape = EscapeMode::default();
        let EscapeTick::Active { proposals, .. } = hold_escape.tick(&hold_world, 0.0, &opts) else {
            panic!("expected active hold escape while docked in sun");
        };
        assert!(
            !proposals.iter().any(|p| matches!(p.command, ShipCommand::Undock)),
            "Hold-only backup with no destination must not undock needlessly: {proposals:?}"
        );
    }

    #[test]
    fn arbiter_state_load_records_outcome_for_unreadable_dropped_script_goal() {
        let dir = std::env::temp_dir().join(format!(
            "gmind-arbiter-dropped-order-{}-{}",
            std::process::id(),
            now_ms()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("daemon_state.json");

        // One readable wait goal, one unreadable script goal (e.g. a step from another version),
        // one unreadable script goal whose outcome is already recorded, and one unreadable stack
        // goal with no order_id.
        let mut state = ArbiterState::default();
        state.completed_missions.insert("kept-done:abc".into());
        state.order_outcomes.insert(
            "already-recorded#1".into(),
            crate::script_ipc::OrderOutcome::done("already-recorded#1", "already done", 1, None),
        );
        let mut json = serde_json::to_value(&state).unwrap();
        json["goals"] = json!([
            {
                "id": "readable-wait",
                "priority": 1,
                "goal": {"kind": "wait_until", "until_ms": 9999999999999u64}
            },
            {
                "id": "dropped-script-order",
                "priority": 1,
                "order_id": "haul#100",
                "script_id": "coordinator",
                "goal": {
                    "kind": "delegated_step",
                    "step": {"do": "future_flight_step_v99", "to": "home"}
                }
            },
            {
                "id": "dropped-with-existing-outcome",
                "priority": 1,
                "order_id": "already-recorded#1",
                "script_id": "coordinator",
                "goal": {
                    "kind": "delegated_step",
                    "step": {"do": "future_flight_step_v99", "to": "point"}
                }
            },
            {
                "id": "dropped-stack-mission",
                "priority": 2,
                "goal": {
                    "kind": "delegated_step",
                    "step": {"do": "future_flight_step_v99", "to": "shade"}
                }
            }
        ]);
        std::fs::write(&path, serde_json::to_string_pretty(&json).unwrap()).unwrap();

        let mut loaded = ArbiterState::load(&path).unwrap();
        assert_eq!(loaded.goals.len(), 1, "only the readable goal must remain");
        assert_eq!(loaded.goals[0].id, "readable-wait");
        assert!(loaded.completed_missions.contains("kept-done:abc"));

        let outcome = loaded
            .order_outcomes
            .get("haul#100")
            .expect("dropped script goal order_id must get a recorded outcome");
        assert!(!outcome.done);
        assert_eq!(outcome.state, crate::script_ipc::OrderState::Failed);
        assert_eq!(outcome.reason, "outcome_unknown");
        assert_eq!(outcome.step, -1);

        let existing = loaded.order_outcomes.get("already-recorded#1").unwrap();
        assert!(existing.done, "existing outcome must not be overwritten");
        assert_eq!(
            loaded.order_outcomes.len(),
            2,
            "dropped stack goal without order_id must not create an outcome"
        );

        // Persisting and reloading keeps the recorded outcome.
        loaded.file = Some(path.clone());
        loaded.save().unwrap();
        let reloaded = ArbiterState::load(&path).unwrap();
        assert_eq!(
            reloaded.order_outcomes.get("haul#100").map(|o| o.reason.as_str()),
            Some("outcome_unknown")
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn deactivate_leap_targets_the_first_online_leap_that_flight_starts() {
        // Proof for #80: with three online Leaps (101, 102, 103), parse_fitted_modules,
        // parse_abilities, and resolve_ability all name the first online Leap (101), and the
        // arbiter's DeactivateLeap deactivates that same started Leap (or the sole trimmed
        // online Leap recorded in Kept::online_leaps when a stale cache still holds 101).
        let mods = json!({
            "modules": [
                {"module_id": 100, "type_name": "Leap", "online": false},
                {"module_id": 101, "type_name": "Leap", "online": true},
                {"module_id": 102, "type_name": "Leap", "online": true},
                {"module_id": 103, "type_name": "Leap", "online": true},
                {"module_id": 201, "type_name": "Leap Booster", "online": true}
            ]
        });
        let abilities = json!({
            "ship_powered": true,
            "modules": [
                {"module_id": 100, "name": "Leap", "online": false, "abilities": []},
                {"module_id": 101, "name": "Leap", "online": true, "abilities": [
                    {"ability": "activate_effect", "usable": true}
                ]},
                {"module_id": 102, "name": "Leap", "online": true, "abilities": [
                    {"ability": "activate_effect", "usable": true}
                ]},
                {"module_id": 103, "name": "Leap", "online": true, "abilities": [
                    {"ability": "activate_effect", "usable": true}
                ]}
            ]
        });

        let parsed_mods = ghost_world::wire::parse_fitted_modules(&mods);
        let parsed_ab = ghost_world::wire::parse_abilities(&abilities);

        let mut client = MockClient::new();
        client.set_default("list_abilities", abilities);
        client.set_default("list_modules", mods);
        client.set_default("deactivate_module", json!({"issued": true}));
        let resolved = crate::resolve_ability(&mut client, "Leap").await.unwrap();

        assert_eq!(parsed_mods.leap_module_id, Some(json!(101)));
        assert_eq!(parsed_ab.leap_module_id, Some(json!(101)));
        assert_eq!(resolved.module_id, Some(json!(101)));

        let mut world = world_of(ship_at_rest());
        world.fitted_leap_id = parsed_mods.leap_module_id;
        let opts = RunOptions::default();
        execute_arbiter_command(&mut client, &world, &ShipCommand::DeactivateLeap, 0.0, &opts)
            .await
            .unwrap();
        let deactivated: Vec<Value> = client
            .history()
            .iter()
            .filter(|c| c.command == "deactivate_module")
            .map(|c| c.arguments["module_id"].clone())
            .collect();
        assert_eq!(
            deactivated,
            vec![json!(101)],
            "DeactivateLeap must stop the same first online Leap that resolve_ability started"
        );

        // When trim_extra_online_leaps offlined 101 and 102 leaving only 103 in Kept::online_leaps
        // while world.fitted_leap_id is still cached as 101, DeactivateLeap stops 103.
        struct KeptMockClient {
            inner: MockClient,
            kept: gmind_client::Kept,
        }
        impl GhostClient for KeptMockClient {
            type Beside = <MockClient as GhostClient>::Beside;
            async fn beside(&self) -> Result<Self::Beside> {
                self.inner.beside().await
            }
            async fn call(&mut self, command: &str, arguments: Value) -> Result<Value> {
                self.inner.call(command, arguments).await
            }
            fn kept(&mut self) -> Option<gmind_client::KeptGuard<'_>> {
                Some(gmind_client::KeptGuard::Borrowed(&mut self.kept))
            }
            fn since_landing(&self) -> Option<std::time::Duration> {
                self.inner.since_landing()
            }
            fn recent_events(&self, name: &str, within: std::time::Duration) -> Option<Vec<Value>> {
                self.inner.recent_events(name, within)
            }
            fn set_harmless(&self, ships: std::collections::HashSet<String>) {
                self.inner.set_harmless(ships);
            }
            fn is_in_front(&self) -> Option<bool> {
                self.inner.is_in_front()
            }
            fn holds_lease(&self) -> bool {
                self.inner.holds_lease()
            }
            async fn try_claim(&mut self, controller_id: &str, ttl_seconds: u32) -> Result<Value> {
                self.inner.try_claim(controller_id, ttl_seconds).await
            }
            async fn release(&mut self) -> Result<()> {
                self.inner.release().await
            }
            async fn wait_event(
                &mut self,
                names: &[&str],
                timeout: std::time::Duration,
            ) -> Result<Option<Value>> {
                self.inner.wait_event(names, timeout).await
            }
        }
        let mut trimmed_inner = MockClient::new();
        trimmed_inner.set_default("deactivate_module", json!({"issued": true}));
        let kept = gmind_client::Kept {
            online_leaps: Some(("self-1".to_string(), vec![103])),
            ..gmind_client::Kept::default()
        };
        let mut trimmed_client = KeptMockClient { inner: trimmed_inner, kept };
        execute_arbiter_command(
            &mut trimmed_client,
            &world,
            &ShipCommand::DeactivateLeap,
            0.0,
            &opts,
        )
        .await
        .unwrap();
        let trimmed_deactivated: Vec<Value> = trimmed_client
            .inner
            .history()
            .iter()
            .filter(|c| c.command == "deactivate_module")
            .map(|c| c.arguments["module_id"].clone())
            .collect();
        assert_eq!(
            trimmed_deactivated,
            vec![json!(103)],
            "DeactivateLeap must respect Kept::online_leaps when a trim offlined cached 101"
        );
    }

    #[test]
    fn pending_switch_stops_sequence_at_step_boundary_without_starting_next_step() {
        let steps = crate::step::parse_mission_str(
            r#"[
                {"do": "wait", "seconds": 5, "reason": "hold", "until": "timer_elapsed"},
                {"do": "flight", "to": "point", "point": [100000.0, 2000.0, 0.0]}
            ]"#,
        )
        .unwrap();
        let mut goal = mission_to_active_goal("seq-sw", 2, "sha", &steps).unwrap();
        let mut world = hot_world();
        world.now_ms = 1_000;
        // Start WaitUntil (deadline = 6_000).
        assert!(matches!(goal.tick(&world), GoalTick::Blocked(_)));
        assert_eq!(goal.completed_steps_count(), 0);

        // Request coordinator switch during step 0.
        let mut state = ArbiterState::default();
        state.goals.push(goal);
        assert!(state
            .request_switch_for_goal("seq-sw", Some("job-x".into()), None, 2_000)
            .is_some());

        // When WaitUntil finishes at t = 6_500, cursor advances to 1 and Sequence MUST block
        // instead of proposing step 1 on the same tick.
        world.now_ms = 6_500;
        let tick = state.goals[0].tick(&world);
        assert!(matches!(tick, GoalTick::Blocked(ref why) if why.contains("coordinator switch")), "{tick:?}");
        assert_eq!(state.goals[0].completed_steps_count(), 1);
    }

    #[test]
    fn shade_leap_backoff_lifts_when_moved_on_or_when_sublight_exceeds_injury_time() {
        let from = [0.0, 0.0, 0.0];
        let to = [70_000.0, 0.0, 0.0];
        let other_shade = [0.0, 70_000.0, 0.0];
        let mut world = hot_world();
        world.now_ms = 1_000;
        world.ws.ship_params.cruise_speed_mps = 143.0;
        world.ws.ship_params.has_online_leap = true;
        world.ws.ship_params.leap_speed_mps = 6_000.0;
        world.snap.external_k = 200.0;
        world.snap.internal_k = 300.0;
        world.snap.overheat_at_k = 500.0;
        world.ws.heat_grace = 0.0;
        world.ws.heat_triggered = false;

        let mut esc = EscapeMode::default();
        esc.note_shade_leap_blocked_at(world.now_ms, Some((from, to)));
        world.now_ms = 10_000;
        // Same place, same line, plenty of time before injury: backoff holds.
        assert!(esc.shade_leap_backoff_active(&world, from, to));

        // Moved 50 km further on: backoff lifts immediately.
        assert!(!esc.shade_leap_backoff_active(&world, [50_000.0, 0.0, 0.0], to));
        assert_eq!(esc.shade_leap_backoff_until_ms, 0);

        // Aiming at another shade lifts the backoff immediately.
        esc.note_shade_leap_blocked_at(world.now_ms, Some((from, to)));
        assert!(!esc.shade_leap_backoff_active(&world, from, other_shade));
        assert_eq!(esc.shade_leap_backoff_until_ms, 0);

        // Same place and line, but sublight takes longer than time left before injury: ignored.
        esc.note_shade_leap_blocked_at(world.now_ms, Some((from, to)));
        world.snap.external_k = 666.0;
        world.snap.internal_k = 505.0;
        world.ws.heat_grace = 0.5;
        assert!(!esc.shade_leap_backoff_active(&world, from, to));
    }

    #[tokio::test(start_paused = true)]
    async fn deactivate_leap_repeats_lost_release() {
        struct LostReleaseMock {
            drop_first: bool,
            deactivates: usize,
            stops: usize,
            max_speed: f64,
        }
        impl GhostClient for LostReleaseMock {
            type Beside = Self;
            async fn beside(&self) -> Result<Self::Beside> {
                anyhow::bail!("unused")
            }
            async fn call(&mut self, command: &str, _arguments: Value) -> Result<Value> {
                match command {
                    "deactivate_module" => {
                        self.deactivates += 1;
                        if self.drop_first {
                            self.drop_first = false;
                        } else {
                            self.max_speed = 76.0;
                        }
                        Ok(json!({"issued": true}))
                    }
                    "stop" => {
                        self.stops += 1;
                        Ok(json!({"issued": true}))
                    }
                    "get_ship_state" => Ok(json!({"max_speed": self.max_speed})),
                    _ => Ok(json!({})),
                }
            }
            fn kept(&mut self) -> Option<gmind_client::KeptGuard<'_>> {
                None
            }
            fn since_landing(&self) -> Option<std::time::Duration> {
                None
            }
            fn recent_events(&self, _name: &str, _within: std::time::Duration) -> Option<Vec<Value>> {
                None
            }
            fn set_harmless(&self, _ships: std::collections::HashSet<String>) {}
            fn is_in_front(&self) -> Option<bool> {
                None
            }
            fn holds_lease(&self) -> bool {
                true
            }
            async fn try_claim(&mut self, _controller_id: &str, _ttl_seconds: u32) -> Result<Value> {
                Ok(json!({}))
            }
            async fn release(&mut self) -> Result<()> {
                Ok(())
            }
            async fn wait_event(
                &mut self,
                _names: &[&str],
                timeout: std::time::Duration,
            ) -> Result<Option<Value>> {
                tokio::time::advance(timeout).await;
                Ok(None)
            }
        }
        let mut world = world_of(ship_at_rest());
        world.fitted_leap_id = Some(json!(101));
        let opts = RunOptions::default();
        let mut client = LostReleaseMock {
            drop_first: true,
            deactivates: 0,
            stops: 0,
            max_speed: 7_100.0,
        };
        execute_arbiter_command(&mut client, &world, &ShipCommand::DeactivateLeap, 0.0, &opts)
            .await
            .unwrap();
        assert_eq!((client.deactivates, client.stops), (2, 2));
    }

    #[test]
    fn escape_moving_away_in_sun_stops_within_two_ticks_on_engines_and_leap() {
        let shade = [10_000.0, 0.0, 0.0];
        let make_world = |pos: Vec3, vel: Vec3, speed: f64, max_speed: Option<f64>, now_ms: u64| {
            let mut snap = crate::safety::snapshot_from_values(
                &json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 42, "position": pos, "speed": speed, "max_speed": max_speed}),
                &json!({"external": 620.0, "internal": 505.0, "overheat_at": 500.0}),
                &json!({"shell_points": 5.0, "shell_points_cap": 100.0}),
                &json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
                &json!({"ships": []}),
                &SafetyLimits::default(),
            );
            snap.max_speed = max_speed;
            let mut world = world_of(snap);
            world.now_ms = now_ms;
            world.ws.pos = pos;
            world.ws.vel = vel;
            world.ws.speed_mps = speed;
            world.fitted_leap_id = Some(json!(9));
            let mut plan = evaluate_backup_decision(&world.ws).1.unwrap();
            plan.primitive = BackupPrimitive::Shade {
                occluder_ball_id: "rock-1".into(),
                point: shade,
                use_leap: false,
                from_atlas_fallback: false,
                in_kill_zone: false,
                despawnable: false,
                undock_first: false,
            };
            world.chain_state = ChainState::Closed {
                best_backup: plan,
                reason: "sunlight".into(),
            };
            world
        };
        let opts = RunOptions::default();

        // Engines: moving away from shade stops within two ticks.
        let mut eng = EscapeMode::default();
        let _ = eng.tick(&make_world([0.0, 0.0, 0.0], [50.0, 0.0, 0.0], 50.0, Some(78.0), 1_000), 0.0, &opts);
        let _ = eng.tick(&make_world([-200.0, 0.0, 0.0], [-50.0, 0.0, 0.0], 50.0, Some(78.0), 2_000), 0.0, &opts);
        match eng.tick(&make_world([-400.0, 0.0, 0.0], [-50.0, 0.0, 0.0], 50.0, Some(78.0), 3_000), 0.0, &opts) {
            EscapeTick::Active { proposals, .. } => {
                assert!(
                    proposals.iter().any(|p| matches!(p.command, ShipCommand::Stop)),
                    "expected Stop after moving away on engines for two ticks: {proposals:?}"
                );
                assert!(eng.last_escape_fly.is_none());
            }
            other => panic!("expected Active, got {other:?}"),
        }

        // Known Leap moving away from shade lets go at once.
        let mut leap = EscapeMode {
            is_leaping: true,
            is_driven: true,
            ..Default::default()
        };
        match leap.tick(&make_world([0.0, 0.0, 0.0], [-2_000.0, 0.0, 0.0], 2_000.0, Some(7_200.0), 1_000), 0.0, &opts) {
            EscapeTick::Active { proposals, .. } => {
                assert!(
                    proposals.iter().any(|p| matches!(p.command, ShipCommand::DeactivateLeap)),
                    "expected DeactivateLeap for a known Leap moving away from shade: {proposals:?}"
                );
            }
            other => panic!("expected Active, got {other:?}"),
        }
    }

    #[test]
    fn note_engine_limit_resets_on_new_hull() {
        let mut esc = EscapeMode::default();
        esc.note_engine_limit(Some("hull-a"), 0.0, Some(77.7));
        assert_eq!(esc.engine_limit_mps, Some(77.7));
        esc.note_engine_limit(Some("hull-b"), 0.0, Some(720.0));
        assert_eq!(esc.engine_limit_mps, Some(720.0));
        let threshold = (esc.engine_limit_mps.unwrap_or(0.0) * 1.5).max(LEAPING_MPS);
        assert!(720.0 <= threshold, "faster hull engines must not be taken for a Leap");
    }

    #[test]
    fn escape_fly_closing_requires_accepted_order_and_progress() {
        let mut world = hot_world();
        world.ws.pos = [10_000.0, 0.0, 0.0];
        world.ws.vel = [0.0, 0.0, 0.0];
        let target = [50_000.0, 0.0, 0.0];

        // Unaccepted latch must NOT be reported as closing/active escape.
        let mut esc = EscapeMode {
            active: true,
            last_escape_fly: Some((target, 1_000)),
            escape_fly_accepted: false,
            ..EscapeMode::default()
        };
        assert!(!esc.escape_fly_closing(&world));

        // Accepted order with zero velocity and no closing progress must NOT report closing.
        esc.escape_fly_accepted = true;
        esc.escape_fly_progress = Some(EscapeFlyProgress {
            started_ms: 1_000,
            best_dist_m: 40_000.0,
            best_dist_ms: 1_000,
            last_dist_m: 40_000.0,
            growing_ticks: 0,
            is_away: false,
        });
        assert!(!esc.escape_fly_closing(&world));

        // Moving away from target is not closing.
        world.ws.vel = [-50.0, 0.0, 0.0];
        assert!(!esc.escape_fly_closing(&world));

        // Moving toward target while accepted IS closing.
        world.ws.vel = [50.0, 0.0, 0.0];
        assert!(esc.escape_fly_closing(&world));

        // Active Leap while accepted counts as closing.
        world.ws.vel = [0.0, 0.0, 0.0];
        world.ws.leaping = true;
        assert!(esc.escape_fly_closing(&world));
    }
}
