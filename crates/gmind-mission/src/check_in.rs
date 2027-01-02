//! Timer 1: periodic coordinator mission check-ins and no-progress stuck detection.
//!
//! During a coordinator mission, gmind checks in on a fixed cadence (default 2 minutes, replaceable
//! per mission) reporting either one number for what is left to do (`remaining`) or the stated
//! Unix-ms end time of an active planned wait (`wait_until_ms`). Planned wait end times are
//! anchored per wait episode so a stalled wait cannot slide forward forever. After `N` check-ins
//! (default 3, replaceable per mission) where `remaining` has not dropped and no unexpired wait
//! was planned, gmind flags the mission as stuck so the session brings the ship to a safe place
//! and ends the mission with a concrete reason.

use crate::arbiter::{ActiveGoal, ArbiterWorld, GoalKind};
use crate::daemon::now_ms;
use crate::runner::RunOptions;
use crate::safety::SafetyLimits;
use crate::script_ipc::{
    CheckInReply, CheckInReport, DEFAULT_CHECK_IN_EVERY_S, DEFAULT_STUCK_AFTER_CHECK_INS,
    ScriptSleepInfo,
};
use crate::step::{FlightTo, Step};
use crate::telemetry::{FlightWatch, LogSink};
use anyhow::Result;
use ghost_world::shapes::{norm, sub};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};
use tokio::time::Instant;

/// Minimum drop in `remaining` that counts as real progress (slow progress is never stuck).
const PROGRESS_EPS: f64 = 1e-9;
/// How much nearer (m) than ever before a flight has to come between two check-ins. A ship that circles is now nearer,
/// now farther, and gets nowhere.
const NEARER_M: f64 = 0.5;
/// Conservative upper bound (ms) when estimating an unstated cooling/recharge wait end time.
const MAX_ESTIMATED_WAIT_MS: u64 = 300_000;
/// Minimum floor (ms) when estimating an unstated cooling/recharge wait end time.
const MIN_ESTIMATED_WAIT_MS: u64 = 30_000;
/// Large decreasing ceiling used to turn completed cast counts into a monotone `casts_left` metric
/// when a multi-cast step does not declare an explicit leg count.
const OPEN_CASTS_CEILING: u64 = 1_000_000;

/// Metadata for an active script `sleep(...)` heartbeat recorded by the daemon.
#[derive(Debug, Clone, PartialEq)]
pub struct ActiveScriptSleep {
    pub script_id: String,
    pub reason: Option<String>,
    pub until: Option<String>,
    pub started_ms: u64,
    pub max_s: f64,
}

/// Live context passed into [`CheckInTracker::tick`] on each daemon tick (both in the main loop
/// and during delegated steps inside `MachineWork::beside`).
pub struct CheckInContext<'a> {
    pub now_ms: u64,
    pub world: &'a ArbiterWorld,
    pub limits: &'a SafetyLimits,
    pub is_parking: bool,
    pub cached_cargo: Option<&'a Value>,
    pub cached_industry: Option<&'a Value>,
    pub flight_watch: Option<&'a FlightWatch>,
    pub script_progress_left: &'a HashMap<String, f64>,
    pub active_script_sleep: Option<&'a ActiveScriptSleep>,
    pub safety_held_goals: &'a HashSet<String>,
    pub has_responder: bool,
}

/// One due check-in produced by [`CheckInTracker::tick`].
#[derive(Debug, Clone, PartialEq)]
pub struct CheckInEvent {
    pub report: CheckInReport,
    pub detail: String,
    pub stuck_reason: Option<String>,
}

/// Heap-allocated Timer 1 check-in and script sleep/progress state shared between `Session` and
/// `MachineWork::beside` (kept off `Session`'s stack frame to stay well within debug stack limits).
pub(crate) struct CheckInRuntime {
    pub active_script_sleep: Option<ActiveScriptSleep>,
    pub script_progress_left: HashMap<String, f64>,
    pub safety_held_goals: HashSet<String>,
    pub tracker: CheckInTracker,
    clock_origin: (u64, Instant),
    pub in_flight: Option<(
        String,
        tokio::task::JoinHandle<Result<Option<CheckInReply>>>,
    )>,
    pub pending_stuck: Vec<(String, String)>,
}

impl CheckInRuntime {
    pub fn new() -> Self {
        Self {
            active_script_sleep: None,
            script_progress_left: HashMap::new(),
            safety_held_goals: HashSet::new(),
            tracker: CheckInTracker::new(),
            clock_origin: (now_ms(), Instant::now()),
            in_flight: None,
            pending_stuck: Vec::new(),
        }
    }

    pub fn clock_ms(&self) -> u64 {
        self.clock_origin
            .0
            .saturating_add(self.clock_origin.1.elapsed().as_millis() as u64)
    }

    /// Records explicit numeric remaining work (`left` or `remaining`) reported by a script via
    /// `progress(...)`.
    pub fn record_script_progress(&mut self, script_id: &str, counts: &BTreeMap<String, f64>) {
        if let Some(&left) = counts.get("left").or_else(|| counts.get("remaining"))
            && left.is_finite()
        {
            self.script_progress_left.insert(script_id.to_owned(), left);
        }
    }

    /// Records or clears an active script `sleep(...)` heartbeat, keeping `operation/wait_entered`
    /// and `operation/wait_exited` paired cleanly across both main ticks and delegated steps.
    pub fn record_script_sleep(
        &mut self,
        script_id: &str,
        sleep: Option<ScriptSleepInfo>,
        log: Option<&LogSink>,
    ) {
        let clock_now_ms = self.clock_ms();
        if let Some(info) = sleep {
            let same_sleep = self.active_script_sleep.as_ref().is_some_and(|cur| {
                cur.script_id == script_id && cur.reason == info.reason && cur.until == info.until
            });
            if !same_sleep {
                if let Some(prev) = self.active_script_sleep.take()
                    && let Some(log) = log
                {
                    let mut exit = json!({"scope": "script", "script_id": prev.script_id});
                    if let Some(r) = prev.reason {
                        exit["reason"] = json!(r);
                    }
                    log.write("operation", "wait_exited", exit);
                }
                if let Some(log) = log {
                    let mut payload = json!({
                        "scope": "script",
                        "script_id": script_id,
                        "expected_duration_ms": (info.max_s.max(0.0) * 1_000.0).round() as u64,
                    });
                    if let Some(r) = info.reason.as_deref() {
                        payload["reason"] = json!(r);
                    }
                    if let Some(u) = info.until.as_deref() {
                        payload["until"] = json!(u);
                    }
                    log.write("operation", "wait_entered", payload);
                }
                self.active_script_sleep = Some(ActiveScriptSleep {
                    script_id: script_id.to_owned(),
                    reason: info.reason,
                    until: info.until,
                    started_ms: clock_now_ms,
                    max_s: info.max_s,
                });
            }
        } else {
            self.clear_script_sleep(script_id, log);
        }
    }

    pub fn clear_script_sleep(&mut self, script_id: &str, log: Option<&LogSink>) {
        if let Some(prev) = self
            .active_script_sleep
            .take_if(|cur| cur.script_id == script_id)
            && let Some(log) = log
        {
            let mut exit = json!({"scope": "script", "script_id": prev.script_id});
            if let Some(r) = prev.reason {
                exit["reason"] = json!(r);
            }
            log.write("operation", "wait_exited", exit);
        }
    }

    pub fn clear_script(&mut self, script_id: &str, log: Option<&LogSink>) {
        self.script_progress_left.remove(script_id);
        self.clear_script_sleep(script_id, log);
    }

    pub fn clear_script_prefix(&mut self, prefix: &str, log: Option<&LogSink>) {
        self.script_progress_left
            .retain(|sid, _| !sid.starts_with(prefix));
        if let Some(prev) = self
            .active_script_sleep
            .take_if(|cur| cur.script_id.starts_with(prefix))
            && let Some(log) = log
        {
            let mut exit = json!({"scope": "script", "script_id": prev.script_id});
            if let Some(r) = prev.reason {
                exit["reason"] = json!(r);
            }
            log.write("operation", "wait_exited", exit);
        }
    }

    pub fn queue_stuck(&mut self, goal_id: String, reason: String) {
        if !self.pending_stuck.iter().any(|(gid, _)| gid == &goal_id) {
            self.pending_stuck.push((goal_id, reason));
        }
    }

    pub fn has_pending_stuck(&self, goal_id: &str) -> bool {
        self.pending_stuck.iter().any(|(gid, _)| gid == goal_id)
    }

    pub fn take_pending_stuck(&mut self, goal_id: &str) -> Option<String> {
        let pos = self.pending_stuck.iter().position(|(gid, _)| gid == goal_id)?;
        Some(self.pending_stuck.remove(pos).1)
    }

    /// Reaps any completed non-blocking check-in reply (no answer or error means carry on).
    /// Returns `Some((goal_id, to_job, reason))` when the coordinator replied with `CheckInReply::Switch`.
    pub async fn reap_in_flight(
        &mut self,
        options: &RunOptions,
    ) -> Option<(String, Option<String>, Option<String>)> {
        let (gid, handle) = self.in_flight.take_if(|(_, h)| h.is_finished())?;
        match handle.await {
            Ok(Ok(Some(reply))) => {
                options.log_decision(
                    "mission_check_in_reply",
                    json!({"goal_id": gid, "answered": true, "reply": reply}),
                );
                if let CheckInReply::Switch { to_job, reason } = reply {
                    return Some((gid, to_job, reason));
                }
            }
            Ok(Ok(None)) => {
                options.log_decision(
                    "mission_check_in_reply",
                    json!({"goal_id": gid, "answered": false, "reply": null}),
                );
            }
            Ok(Err(err)) => {
                options.log_decision(
                    "mission_check_in_reply",
                    json!({"goal_id": gid, "answered": false, "error": format!("{err:#}")}),
                );
            }
            Err(err) => {
                options.log_decision(
                    "mission_check_in_reply",
                    json!({"goal_id": gid, "answered": false, "error": format!("join error: {err}")}),
                );
            }
        }
        None
    }

    /// Evaluates due check-ins, logs each `mission_check_in`, dispatches non-blocking coordinator
    /// check-in RPCs for non-stuck reports, and queues any newly detected stuck goals into
    /// `self.pending_stuck`.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_and_dispatch(
        &mut self,
        goals: &[ActiveGoal],
        world: &ArbiterWorld,
        is_parking: bool,
        cached_cargo: Option<&Value>,
        cached_industry: Option<&Value>,
        flight_watch: Option<&FlightWatch>,
        options: &RunOptions,
    ) {
        let ctx = CheckInContext {
            now_ms: self.clock_ms(),
            world,
            limits: &options.limits,
            is_parking,
            cached_cargo,
            cached_industry,
            flight_watch,
            script_progress_left: &self.script_progress_left,
            active_script_sleep: self.active_script_sleep.as_ref(),
            safety_held_goals: &self.safety_held_goals,
            has_responder: options.check_in.is_some(),
        };
        let events = self.tracker.tick(goals, &ctx);
        for ev in events {
            let mut log_payload = serde_json::to_value(&ev.report).unwrap_or_else(|_| json!({}));
            if let Some(obj) = log_payload.as_object_mut() {
                obj.insert("detail".to_owned(), json!(ev.detail));
                if let Some(ref why) = ev.stuck_reason {
                    obj.insert("stuck".to_owned(), json!(true));
                    obj.insert("stuck_reason".to_owned(), json!(why));
                }
            }
            options.log_decision("mission_check_in", log_payload);

            if let Some(stuck_reason) = ev.stuck_reason {
                self.queue_stuck(ev.report.goal_id, stuck_reason);
            } else if let Some(responder) = options.check_in.clone() {
                // If a previous check-in call is still unanswered by the next cadence, drop it
                // cleanly ("without an answer the mission goes on") and send the fresh check-in.
                if let Some((prev_gid, prev_handle)) = self.in_flight.take() {
                    prev_handle.abort();
                    options.log_decision(
                        "mission_check_in_reply",
                        json!({"goal_id": prev_gid, "answered": false, "timed_out": true}),
                    );
                }
                let gid = ev.report.goal_id.clone();
                let report = ev.report;
                let handle = tokio::spawn(async move { responder.check_in(report).await });
                self.in_flight = Some((gid, handle));
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct AnchoredWait {
    key: String,
    until_ms: u64,
}

/// The least distance left on a leg, as seen at every tick.
#[derive(Debug, Clone)]
struct Nearest {
    /// The step, and where the ship was last sent.
    leg: (usize, Option<[f64; 3]>),
    least_m: f64,
    /// What it was at the last check-in on this leg.
    before_m: Option<f64>,
}

#[derive(Debug, Clone)]
struct GoalCheckInState {
    next_check_in_ms: u64,
    check_in_every_s: f64,
    check_in_every_ms: u64,
    stuck_after_check_ins: u32,
    best_by_unit: HashMap<String, f64>,
    last_step_idx: usize,
    last_flight_seq: u64,
    flat_check_ins: u32,
    step_baselines: HashMap<usize, f64>,
    anchored_wait: Option<AnchoredWait>,
    nearest: Option<Nearest>,
}

impl GoalCheckInState {
    fn note_distance(&mut self, goal: &ActiveGoal, ctx: &CheckInContext<'_>) {
        let metric = measure_current_step_metric(goal, ctx);
        let Some((left_m, _, _)) = metric.filter(|(_, unit, _)| is_distance(unit)) else {
            self.nearest = None;
            return;
        };
        let leg = (goal.steps_done(), ctx.flight_watch.and_then(|fw| fw.flight_target));
        match &mut self.nearest {
            Some(nearest) if nearest.leg == leg => nearest.least_m = nearest.least_m.min(left_m),
            nearest => *nearest = Some(Nearest { leg, least_m: left_m, before_m: None }),
        }
    }

    /// Whether the ship has come no nearer on this leg since the last check-in, however much it moved.
    fn came_no_nearer(&mut self) -> bool {
        self.nearest.as_mut().is_some_and(|nearest| {
            let before_m = nearest.before_m.replace(nearest.least_m);
            before_m.is_some_and(|before_m| nearest.least_m > before_m - NEARER_M)
        })
    }
}

/// True when `goal` participates in Timer 1 coordinator check-ins.
///
/// Covers:
/// - Any mission (script or stacked) carrying explicit `check_in_every_s` or
///   `stuck_after_check_ins` overrides.
/// - Every remote coordinator order (`remote:<npub>:...`).
/// - Any script order when a coordinator [`crate::run_options::CheckInResponder`] is attached.
///
/// Standalone local `gmind run` scripts and stacked missions without explicit overrides stay free
/// of any generic daemon stuck timer.
pub fn is_coordinator_goal(goal: &ActiveGoal, has_responder: bool) -> bool {
    if goal.cancelling
        || goal.completed_steps_count() >= goal.steps().len()
        || goal
            .pending_switch
            .as_ref()
            .is_some_and(|sw| sw.stopped_at.is_some())
    {
        return false;
    }
    if goal.check_in_every_s.is_some() || goal.stuck_after_check_ins.is_some() {
        return true;
    }
    goal.order_id.is_some()
        && (goal
            .script_id
            .as_deref()
            .is_some_and(|sid| sid.starts_with("remote:"))
            || has_responder)
}

/// Returns true when a primary progress unit improved, allowing secondary transit metrics
/// (`flight_m_left`) to take a fresh baseline for the next rock, relay, or leg.
fn is_primary_progress_unit(unit: &str) -> bool {
    matches!(
        unit,
        "kg_left" | "m3_left" | "runs_left" | "casts_left" | "k_left" | "mj_left" | "left"
    ) || unit.starts_with("steps+")
        && !unit.ends_with("flight_m_left")
}

/// Whether a unit counts metres left to fly: `m_left`, `flight_m_left`, and both after `steps+`.
fn is_distance(unit: &str) -> bool {
    unit.ends_with("m_left")
}

/// Deterministic per-goal check-in schedule and no-progress stuck tracker.
#[derive(Debug, Default)]
pub struct CheckInTracker {
    goals: HashMap<String, GoalCheckInState>,
}

impl CheckInTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn remove(&mut self, goal_id: &str) {
        self.goals.remove(goal_id);
    }

    /// Evaluates all active coordinator goals at `ctx.now_ms`, emitting a [`CheckInEvent`] for
    /// each goal whose check-in interval has elapsed.
    pub fn tick(&mut self, goals: &[ActiveGoal], ctx: &CheckInContext<'_>) -> Vec<CheckInEvent> {
        let active_ids: HashSet<&str> = goals
            .iter()
            .filter(|g| is_coordinator_goal(g, ctx.has_responder))
            .map(|g| g.id.as_str())
            .collect();
        self.goals.retain(|id, _| active_ids.contains(id.as_str()));

        let cur_flight_seq = ctx.flight_watch.map_or(0, |fw| fw.flight_target_seq);
        let mut events = Vec::new();
        for goal in goals {
            if !is_coordinator_goal(goal, ctx.has_responder) {
                continue;
            }
            let check_in_every_s = goal
                .check_in_every_s
                .filter(|s| s.is_finite() && *s > 0.0)
                .unwrap_or(DEFAULT_CHECK_IN_EVERY_S);
            let check_in_every_ms = (check_in_every_s * 1_000.0).round().max(1.0) as u64;
            let stuck_after_check_ins = goal
                .stuck_after_check_ins
                .filter(|&n| n >= 1)
                .unwrap_or(DEFAULT_STUCK_AFTER_CHECK_INS);

            let state = self.goals.entry(goal.id.clone()).or_insert_with(|| {
                let mut baselines = HashMap::new();
                let (initial_rem, initial_unit, _) = measure_remaining(goal, ctx, &mut baselines);
                let mut best_by_unit = HashMap::new();
                best_by_unit.insert(initial_unit, initial_rem);
                GoalCheckInState {
                    next_check_in_ms: ctx.now_ms.saturating_add(check_in_every_ms),
                    check_in_every_s,
                    check_in_every_ms,
                    stuck_after_check_ins,
                    best_by_unit,
                    last_step_idx: goal.steps_done(),
                    last_flight_seq: cur_flight_seq,
                    flat_check_ins: 0,
                    step_baselines: baselines,
                    anchored_wait: None,
                    nearest: None,
                }
            });
            state.note_distance(goal, ctx);

            if ctx.now_ms < state.next_check_in_ms {
                continue;
            }
            state.next_check_in_ms = ctx.now_ms.saturating_add(state.check_in_every_ms);

            let step = goal.steps_done();
            let total_steps = goal.steps().len().max(1);

            if step != state.last_step_idx {
                state.last_step_idx = step;
                state.best_by_unit.clear();
                state.flat_check_ins = 0;
                state.anchored_wait = None;
            }
            if cur_flight_seq != state.last_flight_seq {
                state.last_flight_seq = cur_flight_seq;
                state
                    .best_by_unit
                    .retain(|u, _| u != "flight_m_left" && !u.ends_with("+flight_m_left"));
            }

            if let Some((wait_key, raw_until_ms, wait_reason)) = measure_planned_wait(goal, ctx) {
                let until_ms = match &mut state.anchored_wait {
                    Some(existing) if existing.key == wait_key => {
                        // Never slide an anchored wait forward endlessly; only accept an earlier end.
                        existing.until_ms = existing.until_ms.min(raw_until_ms);
                        existing.until_ms
                    }
                    slot => {
                        *slot = Some(AnchoredWait {
                            key: wait_key,
                            until_ms: raw_until_ms,
                        });
                        raw_until_ms
                    }
                };
                if ctx.now_ms < until_ms {
                    let report = CheckInReport {
                        goal_id: goal.id.clone(),
                        order_id: goal.order_id.clone(),
                        script_id: goal.script_id.clone(),
                        step,
                        total_steps,
                        remaining: None,
                        remaining_unit: None,
                        wait_until_ms: Some(until_ms),
                        wait_reason: Some(wait_reason.clone()),
                        flat_check_ins: state.flat_check_ins,
                        stuck_after_check_ins: state.stuck_after_check_ins,
                        check_in_every_s: state.check_in_every_s,
                        at_ms: ctx.now_ms,
                    };
                    events.push(CheckInEvent {
                        detail: format!(
                            "step {}/{}: planned wait ({wait_reason}) until {until_ms}",
                            (step + 1).min(total_steps),
                            total_steps
                        ),
                        report,
                        stuck_reason: None,
                    });
                    continue;
                }
            } else {
                state.anchored_wait = None;
            }

            if ctx.safety_held_goals.contains(&goal.id) {
                state.flat_check_ins = 0;
                state.best_by_unit.clear();
                state.nearest = None;
                let report = CheckInReport {
                    goal_id: goal.id.clone(),
                    order_id: goal.order_id.clone(),
                    script_id: goal.script_id.clone(),
                    step,
                    total_steps,
                    remaining: None,
                    remaining_unit: None,
                    wait_until_ms: None,
                    wait_reason: Some("safety_intervention".to_owned()),
                    flat_check_ins: 0,
                    stuck_after_check_ins: state.stuck_after_check_ins,
                    check_in_every_s: state.check_in_every_s,
                    at_ms: ctx.now_ms,
                };
                events.push(CheckInEvent {
                    detail: format!(
                        "step {}/{}: safety_intervention hold",
                        (step + 1).min(total_steps),
                        total_steps
                    ),
                    report,
                    stuck_reason: None,
                });
                continue;
            }

            let (remaining, unit, detail) =
                measure_remaining(goal, ctx, &mut state.step_baselines);
            let circles = state.came_no_nearer() && is_distance(&unit);
            match state.best_by_unit.get(&unit).copied() {
                None => {
                    // First observation in this phase/unit establishes its baseline.
                    state.best_by_unit.insert(unit.clone(), remaining);
                    state.flat_check_ins = 0;
                }
                Some(best) if remaining < best - PROGRESS_EPS && !circles => {
                    state.best_by_unit.insert(unit.clone(), remaining);
                    state.flat_check_ins = 0;
                    if is_primary_progress_unit(&unit) {
                        state
                            .best_by_unit
                            .retain(|u, _| u != "flight_m_left" && !u.ends_with("+flight_m_left"));
                    }
                }
                Some(_) => {
                    state.flat_check_ins = state.flat_check_ins.saturating_add(1);
                }
            }

            let stuck_reason = (state.flat_check_ins >= state.stuck_after_check_ins).then(|| {
                format!(
                    "stuck: no progress across {} check-ins ({detail})",
                    state.flat_check_ins
                )
            });

            let report = CheckInReport {
                goal_id: goal.id.clone(),
                order_id: goal.order_id.clone(),
                script_id: goal.script_id.clone(),
                step,
                total_steps,
                remaining: Some(remaining),
                remaining_unit: Some(unit),
                wait_until_ms: None,
                wait_reason: None,
                flat_check_ins: state.flat_check_ins,
                stuck_after_check_ins: state.stuck_after_check_ins,
                check_in_every_s: state.check_in_every_s,
                at_ms: ctx.now_ms,
            };
            events.push(CheckInEvent {
                report,
                detail,
                stuck_reason,
            });
        }

        events
    }
}

fn current_goal_step(goal: &ActiveGoal) -> Option<&GoalKind> {
    let steps = goal.steps();
    steps.get(goal.steps_done())
}

fn live_internal_and_external_k(ctx: &CheckInContext<'_>) -> (f64, f64) {
    let snap = &ctx.world.snap;
    let ext = ctx
        .flight_watch
        .and_then(|fw| fw.external_k)
        .unwrap_or(snap.external_k);
    let int = ctx
        .flight_watch
        .and_then(|fw| fw.internal_k)
        .unwrap_or(snap.internal_k);
    (int, ext)
}

fn cooling_target_k(ctx: &CheckInContext<'_>) -> f64 {
    let (_, ext_k) = live_internal_and_external_k(ctx);
    (ext_k + 25.0)
        .max(50.0)
        .min((ctx.world.snap.overheat_at_k - 100.0).max(50.0))
}

/// Detects whether `goal` is currently in a planned wait with a stated end time.
/// Returns `(episode_key, until_ms, reason)`.
fn measure_planned_wait(
    goal: &ActiveGoal,
    ctx: &CheckInContext<'_>,
) -> Option<(String, u64, String)> {
    let step_idx = goal.steps_done();
    let now_ms = ctx.now_ms;

    // 1. Explicit script sleep heartbeat with stated max_s.
    if let Some(sleep) = ctx.active_script_sleep
        && goal.script_id.as_deref() == Some(sleep.script_id.as_str())
        && sleep.max_s.is_finite()
        && sleep.max_s > 0.0
    {
        let end_ms = sleep
            .started_ms
            .saturating_add((sleep.max_s * 1_000.0).round() as u64);
        let reason = sleep
            .reason
            .clone()
            .unwrap_or_else(|| "script_sleep".to_owned());
        return Some((format!("script_sleep:{}", sleep.started_ms), end_ms, reason));
    }

    // 2. Active thermal cooling while parked in shade.
    if ctx.is_parking {
        let (int_k, _) = live_internal_and_external_k(ctx);
        let cool_target_k = cooling_target_k(ctx);
        let delta_k = (int_k - cool_target_k).max(0.0);
        let est_ms = ((delta_k * 1_000.0).round() as u64)
            .clamp(MIN_ESTIMATED_WAIT_MS, MAX_ESTIMATED_WAIT_MS);
        return Some((
            format!("step:{step_idx}:cooling"),
            now_ms.saturating_add(est_ms),
            "cooling".to_owned(),
        ));
    }

    // 3. Explicit in-step planned wait reported via LogSink::planned_wait_with / planned_wait_for
    // (shield cooldown, cast charge/cooldown, dock wait, capacitor charge, etc.).
    if let Some(fw) = ctx.flight_watch
        && fw.planned_wait_active
    {
        let reason = fw.planned_wait_reason.unwrap_or("step_wait");
        let started_ms = fw.planned_wait_started_ms.unwrap_or(now_ms);
        let max_ms = fw.planned_wait_max_ms.unwrap_or(MAX_ESTIMATED_WAIT_MS);
        let until_ms = started_ms.saturating_add(max_ms.max(MIN_ESTIMATED_WAIT_MS));
        return Some((
            format!("step:{step_idx}:fw_wait:{reason}:{started_ms}"),
            until_ms,
            reason.to_owned(),
        ));
    }

    // 4. Active cast charge / transit observed in FlightWatch during a delegated step.
    if let Some(fw) = ctx.flight_watch
        && (fw.cast_under_way || fw.cast_plotted || fw.cast_busy_until_ms > now_ms)
    {
        let until_ms = fw
            .cast_phase_left_s
            .filter(|s| s.is_finite() && *s > 0.0)
            .map(|s| now_ms.saturating_add(((s.clamp(5.0, 300.0) + 15.0) * 1_000.0) as u64))
            .unwrap_or_else(|| {
                fw.cast_busy_until_ms
                    .max(now_ms.saturating_add(MIN_ESTIMATED_WAIT_MS))
                    .min(now_ms.saturating_add(MAX_ESTIMATED_WAIT_MS))
            });
        return Some((
            format!("step:{step_idx}:cast:{}", fw.casts_completed),
            until_ms,
            "cast_in_progress".to_owned(),
        ));
    }

    // 5. Step-specific planned waits (WaitUntil, RechargeCap, running CraftOrder / FinishOrders).
    let live_industry = ctx
        .flight_watch
        .and_then(|fw| fw.latest_industry.as_deref())
        .or(ctx.cached_industry);
    match current_goal_step(goal)? {
        GoalKind::WaitUntil { duration_ms, until_ms, reason, .. } => {
            let label = reason.clone().unwrap_or_else(|| "wait_step".to_owned());
            if let Some(end_ms) = *until_ms {
                return Some((format!("step:{step_idx}:wait_until:{end_ms}"), end_ms, label));
            }
            if *duration_ms > 0 {
                return Some((
                    format!("step:{step_idx}:wait_dur:{duration_ms}"),
                    now_ms.saturating_add(*duration_ms),
                    label,
                ));
            }
            None
        }
        GoalKind::RechargeCap { target_mj, .. } => {
            let snap = &ctx.world.snap;
            let has_fuel = snap.fuel.is_none_or(|f| f > 0.0);
            if has_fuel && snap.capacitor + 1e-3 < *target_mj {
                let deficit = (*target_mj - snap.capacitor).max(0.0);
                // Conservative ~2 MJ/s recharge floor, clamped to [30 s, 300 s].
                let est_ms = ((deficit / 2.0 * 1_000.0).round() as u64)
                    .clamp(MIN_ESTIMATED_WAIT_MS, MAX_ESTIMATED_WAIT_MS);
                return Some((
                    format!("step:{step_idx}:recharge"),
                    now_ms.saturating_add(est_ms),
                    "recharging_capacitor".to_owned(),
                ));
            }
            None
        }
        GoalKind::CraftOrder {
            machine_key,
            active_slot_key,
            completed_batches,
            runs_made,
            ..
        } => {
            let target_key = active_slot_key.as_deref().unwrap_or(machine_key.as_str());
            let (job_id, secs_left) =
                running_industry_seconds_left(live_industry, Some(target_key))?;
            let end_ms = now_ms.saturating_add((secs_left.ceil().max(1.0) as u64) * 1_000);
            Some((
                format!(
                    "step:{step_idx}:craft:{job_id}:{completed_batches}:{runs_made}"
                ),
                end_ms,
                "craft_job".to_owned(),
            ))
        }
        GoalKind::FinishOrders { .. } => {
            let (job_id, secs_left) = running_industry_seconds_left(live_industry, None)?;
            let end_ms = now_ms.saturating_add((secs_left.ceil().max(1.0) as u64) * 1_000);
            Some((
                format!("step:{step_idx}:finish_orders:{job_id}"),
                end_ms,
                "craft_job".to_owned(),
            ))
        }
        _ => None,
    }
}

/// Finds the longest remaining running job (`(job_id, seconds_left)`) in `list_industry`
/// matching `machine_key` (or any running machine when `machine_key` is `None`).
///
/// Matches the live `list_industry` schema (`m["name"]`, falling back to `m["type_name"]`) and
/// the same running job states as `parse_industry_slots` (`"running"`, `"active"`,
/// `"in_progress"`).
fn running_industry_seconds_left(
    cached_industry: Option<&Value>,
    machine_key: Option<&str>,
) -> Option<(u64, f64)> {
    let modules = cached_industry?.get("modules")?.as_array()?;
    let mut best: Option<(u64, f64)> = None;
    for m in modules {
        if let Some(key) = machine_key {
            let id_matches = |target: &str| {
                m["module_id"].as_str() == Some(target)
                    || m["module_id"]
                        .as_u64()
                        .is_some_and(|n| target.parse::<u64>().ok() == Some(n))
            };
            let machine_name = m["name"].as_str().or_else(|| m["type_name"].as_str());
            let matches = if let Some(id_str) = key.strip_prefix("id:") {
                id_matches(id_str)
            } else if let Some(type_str) = key.strip_prefix("type:") {
                machine_name.is_some_and(|t| t.eq_ignore_ascii_case(type_str))
            } else {
                machine_name.is_some_and(|t| t.eq_ignore_ascii_case(key)) || id_matches(key)
            };
            if !matches {
                continue;
            }
        }
        let job = &m["job"];
        if job["started_by_you"].as_bool() == Some(false) {
            continue;
        }
        if !matches!(
            job["state"].as_str(),
            Some("running" | "active" | "in_progress")
        ) {
            continue;
        }
        let secs = job["seconds_left"].as_f64()?;
        if !secs.is_finite() || secs <= 0.0 {
            continue;
        }
        let jid = job["job_id"].as_u64().unwrap_or(0);
        if best.is_none_or(|(_, cur)| secs > cur) {
            best = Some((jid, secs));
        }
    }
    best
}

/// Computes one finite number for what is left to do on `goal`.
///
/// - If the owning script explicitly reported `left` / `remaining` via `progress(...)`, returns
///   that exact number.
/// - For single-step missions with a known physical metric (meters to destination, kg left to
///   harvest, free hold m3, craft runs left, casts left, cooling K left), returns that physical
///   quantity directly.
/// - For multi-step missions, returns `steps_after + metric / (metric + baseline)` so the single
///   number drops monotonically both within a step and across step transitions.
fn measure_remaining(
    goal: &ActiveGoal,
    ctx: &CheckInContext<'_>,
    step_baselines: &mut HashMap<usize, f64>,
) -> (f64, String, String) {
    let step_idx = goal.steps_done();
    let total_steps = goal.steps().len().max(1);
    let step_num = (step_idx + 1).min(total_steps);

    // Script-supplied explicit remaining work takes precedence when present.
    if let Some(sid) = goal.script_id.as_deref()
        && let Some(&left) = ctx.script_progress_left.get(sid)
        && left.is_finite()
    {
        return (
            left,
            "left".to_owned(),
            format!("step {step_num}/{total_steps}, left={left:.3}"),
        );
    }

    let steps_after = total_steps.saturating_sub(step_idx + 1) as f64;
    let single_step = total_steps == 1;

    if let Some((metric, unit, label)) = measure_current_step_metric(goal, ctx) {
        if single_step {
            return (
                metric,
                unit.to_owned(),
                format!("step 1/1, {label}"),
            );
        }
        let baseline = *step_baselines
            .entry(step_idx)
            .or_insert_with(|| metric.max(1.0));
        let frac = metric / (metric + baseline);
        let value = steps_after + frac;
        return (
            value,
            format!("steps+{unit}"),
            format!("step {step_num}/{total_steps}, {label}"),
        );
    }

    let fallback = steps_after + 0.5;
    let step_kind = current_goal_step(goal)
        .map(describe_goal_kind)
        .unwrap_or("step");
    (
        fallback,
        "steps".to_owned(),
        format!("step {step_num}/{total_steps} ({step_kind}) unchanged"),
    )
}

fn describe_goal_kind(kind: &GoalKind) -> &'static str {
    match kind {
        GoalKind::RechargeCap { .. } => "recharge",
        GoalKind::WaitUntil { .. } => "wait",
        GoalKind::CraftOrder { .. } => "craft",
        GoalKind::FinishOrders { .. } => "finish_orders",
        GoalKind::DelegatedStep { step, .. } => step.kind(),
        GoalKind::Sequence { .. } => "sequence",
    }
}

/// Extracts a physical remaining metric `(value, unit, detail_label)` for the active step when
/// observable from live ship/cargo/industry/FlightWatch state.
fn measure_current_step_metric(
    goal: &ActiveGoal,
    ctx: &CheckInContext<'_>,
) -> Option<(f64, &'static str, String)> {
    let snap = &ctx.world.snap;
    let fw = ctx.flight_watch;
    let live_pos = fw.and_then(|w| w.position).or(snap.position);
    let live_cargo = fw
        .and_then(|w| w.latest_cargo.as_deref())
        .or(ctx.cached_cargo);

    // If the ship is still parked cooling after the initial 5-minute cooling wait estimate expired,
    // track remaining internal temperature drop so active cooling past 5 minutes counts as progress
    // while genuinely stalled cooling still trips stuck.
    if ctx.is_parking {
        let (int_k, _) = live_internal_and_external_k(ctx);
        let cool_target_k = cooling_target_k(ctx);
        let delta_k = (int_k - cool_target_k).max(0.0);
        return Some((
            delta_k,
            "k_left",
            format!("{delta_k:.1} K left to cool"),
        ));
    }

    match current_goal_step(goal)? {
        GoalKind::CraftOrder {
            target_batches,
            completed_batches,
            runs,
            rest,
            ..
        } => {
            let batches_left = target_batches.saturating_sub(*completed_batches);
            let runs_left =
                (batches_left as f64) * ((*runs).max(1) as f64) + (*rest as f64);
            Some((
                runs_left,
                "runs_left",
                format!("{runs_left:.0} craft run(s) left"),
            ))
        }
        GoalKind::RechargeCap { target_mj, .. } => {
            let deficit = (*target_mj - snap.capacitor).max(0.0);
            Some((
                deficit,
                "mj_left",
                format!("{deficit:.1} MJ left to charge"),
            ))
        }
        GoalKind::DelegatedStep { step, .. } => match step.as_ref() {
            Step::Flight(FlightTo::Point { point: dest, .. })
            | Step::Cast { point: Some(dest), .. } => {
                let pos = live_pos?;
                let dist_m = norm(sub(pos, *dest));
                Some((
                    dist_m,
                    "m_left",
                    format!("{dist_m:.0} m left to target"),
                ))
            }
            Step::Harvest { kind, stock, yields, .. } => {
                // During approach to an asteroid (before mining begins and while still outside
                // laser arrival range), track distance to the active flight target so multi-minute
                // approaches do not appear flat.
                if let Some(w) = fw
                    && !w.mining_active
                    && let (Some(pos), Some(target)) = (live_pos, w.flight_target)
                {
                    let dist_m = norm(sub(pos, target));
                    let arrive_band = w.flight_target_arrival_m.max(150.0) + 150.0;
                    if dist_m > arrive_band {
                        return Some((
                            dist_m,
                            "flight_m_left",
                            format!("{dist_m:.0} m left to asteroid"),
                        ));
                    }
                }
                let cargo = live_cargo?;
                if let Some(target_kg) = *stock {
                    let held = if yields.is_empty() {
                        cargo_item_quantity(cargo, kind)
                    } else {
                        yields
                            .iter()
                            .map(|(item, mult)| cargo_item_quantity(cargo, item) * mult)
                            .sum()
                    };
                    let left = (target_kg - held).max(0.0);
                    return Some((
                        left,
                        "kg_left",
                        format!("{left:.0} {kind} left to harvest"),
                    ));
                }
                let free_m3 = cargo_free_m3(cargo)?;
                Some((
                    free_m3,
                    "m3_left",
                    format!("{free_m3:.1} m3 hold room left"),
                ))
            }
            Step::LaidCast { along, .. } => {
                if let Some(w) = fw
                    && let (Some(pos), Some(target)) = (live_pos, w.flight_target)
                {
                    let dist_m = norm(sub(pos, target));
                    if dist_m > w.flight_target_arrival_m.max(150.0) + 150.0 {
                        return Some((
                            dist_m,
                            "flight_m_left",
                            format!("{dist_m:.0} m left to cast relay"),
                        ));
                    }
                }
                let completed = fw.map_or(0, |w| w.casts_completed);
                let total_legs = (along.len() as u64).saturating_add(1);
                let casts_left = total_legs.saturating_sub(completed) as f64;
                Some((
                    casts_left,
                    "casts_left",
                    format!("{casts_left:.0} cast(s) left"),
                ))
            }
            Step::Cast { point: None, .. }
            | Step::Flight(FlightTo::Home { .. })
            | Step::Jump { .. }
            | Step::DuoCast { .. }
            | Step::StaticCast { .. } => {
                if let Some(w) = fw
                    && let (Some(pos), Some(target)) = (live_pos, w.flight_target)
                {
                    let dist_m = norm(sub(pos, target));
                    if dist_m > w.flight_target_arrival_m.max(150.0) + 150.0 {
                        return Some((
                            dist_m,
                            "flight_m_left",
                            format!("{dist_m:.0} m left to cast point"),
                        ));
                    }
                }
                let completed = fw.map_or(0, |w| w.casts_completed);
                let rem = OPEN_CASTS_CEILING.saturating_sub(completed) as f64;
                Some((
                    rem,
                    "casts_left",
                    format!("{completed} cast(s) completed"),
                ))
            }
            Step::Refuel { .. } => {
                let fuel_cap = snap.fuel_capacity?;
                let fuel = snap.fuel?;
                let left = (fuel_cap - fuel).max(0.0);
                Some((left, "kg_left", format!("{left:.1} kg fuel left to load")))
            }
            Step::Flight(FlightTo::Shade { .. }) => {
                if let Some(w) = fw
                    && let (Some(pos), Some(target)) = (live_pos, w.flight_target)
                {
                    let dist_m = norm(sub(pos, target));
                    if dist_m > w.flight_target_arrival_m.max(100.0) + 100.0 {
                        return Some((
                            dist_m,
                            "flight_m_left",
                            format!("{dist_m:.0} m left to shade"),
                        ));
                    }
                }
                let (_, ext_k) = live_internal_and_external_k(ctx);
                let shaded = ext_k < ctx.limits.sunlit_k;
                let val = if shaded { 0.0 } else { 1.0 };
                Some((
                    val,
                    "shade",
                    if shaded {
                        "in shade".to_owned()
                    } else {
                        format!("still sunlit ({ext_k:.0} K)")
                    },
                ))
            }
            Step::Flight(FlightTo::Dock { .. }) => {
                if let Some(w) = fw
                    && let (Some(pos), Some(target)) = (live_pos, w.flight_target)
                {
                    let dist_m = norm(sub(pos, target));
                    if dist_m > w.flight_target_arrival_m.max(100.0) + 100.0 {
                        return Some((
                            dist_m,
                            "flight_m_left",
                            format!("{dist_m:.0} m left to dock"),
                        ));
                    }
                }
                let docked = fw.map_or(ctx.world.ws.docked, |w| w.docked);
                Some((
                    if docked { 0.0 } else { 1.0 },
                    "dock",
                    if docked { "docked".to_owned() } else { "not yet docked".to_owned() },
                ))
            }
            _ => {
                if let Some(w) = fw
                    && let (Some(pos), Some(target)) = (live_pos, w.flight_target)
                {
                    let dist_m = norm(sub(pos, target));
                    return Some((
                        dist_m,
                        "flight_m_left",
                        format!("{dist_m:.0} m left to leg target"),
                    ));
                }
                None
            }
        },
        _ => None,
    }
}

fn cargo_item_quantity(cargo: &Value, item_name: &str) -> f64 {
    let mut total = 0.0;
    let sum_items = |items: &[Value], out: &mut f64| {
        for item in items {
            let name = item["type_name"]
                .as_str()
                .or_else(|| item["name"].as_str())
                .unwrap_or("");
            if name.eq_ignore_ascii_case(item_name) {
                *out += item["quantity"].as_f64().unwrap_or(0.0);
            }
        }
    };
    if let Some(containers) = cargo.get("containers").and_then(Value::as_array) {
        for c in containers {
            if let Some(items) = c.get("items").and_then(Value::as_array) {
                sum_items(items, &mut total);
            }
        }
    }
    if let Some(items) = cargo.get("items").and_then(Value::as_array) {
        sum_items(items, &mut total);
    }
    total
}

fn cargo_free_m3(cargo: &Value) -> Option<f64> {
    if let Some(containers) = cargo.get("containers").and_then(Value::as_array)
        && !containers.is_empty()
    {
        let mut cap = 0.0;
        let mut used = 0.0;
        for c in containers {
            cap += c["capacity"].as_f64().unwrap_or(0.0);
            used += c["used"].as_f64().unwrap_or(0.0);
        }
        return Some((cap - used).max(0.0));
    }
    let cap = cargo.get("capacity").and_then(Value::as_f64)?;
    let used = cargo.get("used").and_then(Value::as_f64).unwrap_or(0.0);
    Some((cap - used).max(0.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arbiter::mission_to_active_goal;
    use crate::step::parse_mission_str;
    use ghost_world::safety_filter::{RiskEnvelope, WorldState, chain};
    use std::sync::Arc;

    fn sample_world(now_ms: u64, pos: [f64; 3], external_k: f64, internal_k: f64) -> ArbiterWorld {
        let snap = crate::safety::snapshot_from_values(
            &json!({"in_space": true, "solar_system_id": 42, "position": pos, "speed": 0.0}),
            &json!({"external": external_k, "internal": internal_k, "overheat_at": 500.0}),
            &json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 1000.0, "hull_damage": 0.0, "fuel": 500.0, "fuel_capacity": 1000.0, "capacitor": 100.0, "capacitor_capacity": 100.0}),
            &json!({"ships": []}),
            &SafetyLimits::default(),
        );
        ArbiterWorld {
            tick: 1,
            now_ms,
            snap,
            ws: WorldState::default(),
            chain_state: chain(
                &WorldState::default(),
                &RiskEnvelope::default(),
                &ghost_world::safety_filter::SafetyCalibration::default(),
            ),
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

    fn coordinator_goal(steps_json: &str) -> ActiveGoal {
        let steps = parse_mission_str(steps_json).unwrap();
        let mut g = mission_to_active_goal("job-1", 2, "sha", &steps).unwrap();
        g.order_id = Some("remote:npub1coord:job-1#1".into());
        g.script_id = Some("remote:npub1coord:coord".into());
        g
    }

    fn make_ctx<'a>(
        now_ms: u64,
        world: &'a ArbiterWorld,
        limits: &'a SafetyLimits,
        is_parking: bool,
        script_progress_left: &'a HashMap<String, f64>,
    ) -> CheckInContext<'a> {
        static EMPTY_HELD: std::sync::OnceLock<HashSet<String>> = std::sync::OnceLock::new();
        let safety_held_goals = EMPTY_HELD.get_or_init(HashSet::new);
        CheckInContext {
            now_ms,
            world,
            limits,
            is_parking,
            cached_cargo: None,
            cached_industry: None,
            flight_watch: None,
            script_progress_left,
            active_script_sleep: None,
            safety_held_goals,
            has_responder: false,
        }
    }

    #[test]
    fn default_cadence_2min_and_stuck_after_3_flat_check_ins() {
        let mut tracker = CheckInTracker::new();
        let goal = coordinator_goal(r#"[{"do": "flight", "to": "point", "point": [100000, 0, 0]}]"#);
        let limits = SafetyLimits::default();
        let empty_prog = HashMap::new();

        // t=0: initializes baseline (100 km), no check-in yet.
        let w0 = sample_world(0, [0.0, 0.0, 0.0], 2.7, 50.0);
        assert!(tracker.tick(std::slice::from_ref(&goal), &make_ctx(0, &w0, &limits, false, &empty_prog)).is_empty());

        // t=119s: still before 2-minute cadence.
        let w119 = sample_world(119_000, [0.0, 0.0, 0.0], 2.7, 50.0);
        assert!(tracker.tick(std::slice::from_ref(&goal), &make_ctx(119_000, &w119, &limits, false, &empty_prog)).is_empty());

        // t=120s (check-in 1): flat=1, not stuck.
        let w120 = sample_world(120_000, [0.0, 0.0, 0.0], 2.7, 50.0);
        let ev1 = tracker.tick(std::slice::from_ref(&goal), &make_ctx(120_000, &w120, &limits, false, &empty_prog));
        assert_eq!(ev1.len(), 1);
        assert_eq!(ev1[0].report.remaining, Some(100_000.0));
        assert_eq!(ev1[0].report.flat_check_ins, 1);
        assert!(ev1[0].stuck_reason.is_none());

        // t=240s (check-in 2): flat=2, not stuck.
        let w240 = sample_world(240_000, [0.0, 0.0, 0.0], 2.7, 50.0);
        let ev2 = tracker.tick(std::slice::from_ref(&goal), &make_ctx(240_000, &w240, &limits, false, &empty_prog));
        assert_eq!(ev2.len(), 1);
        assert_eq!(ev2[0].report.flat_check_ins, 2);
        assert!(ev2[0].stuck_reason.is_none());

        // t=360s (check-in 3): flat=3 -> STUCK with reason.
        let w360 = sample_world(360_000, [0.0, 0.0, 0.0], 2.7, 50.0);
        let ev3 = tracker.tick(&[goal], &make_ctx(360_000, &w360, &limits, false, &empty_prog));
        assert_eq!(ev3.len(), 1);
        assert_eq!(ev3[0].report.flat_check_ins, 3);
        let why = ev3[0].stuck_reason.as_deref().expect("must flag stuck at 3rd flat check-in");
        assert!(why.starts_with("stuck:"), "{why}");
        assert_eq!(crate::script_ipc::classify_reason(why), "stuck");
    }

    #[test]
    fn slow_progress_is_never_stuck() {
        let mut tracker = CheckInTracker::new();
        let goal = coordinator_goal(r#"[{"do": "flight", "to": "point", "point": [100000, 0, 0]}]"#);
        let limits = SafetyLimits::default();
        let empty_prog = HashMap::new();

        // Crawl just 1 meter every 2 minutes across 10 check-ins (20 minutes).
        for i in 0..=10u64 {
            let now_ms = i * 120_000;
            let x = i as f64;
            let w = sample_world(now_ms, [x, 0.0, 0.0], 2.7, 50.0);
            let evs = tracker.tick(std::slice::from_ref(&goal), &make_ctx(now_ms, &w, &limits, false, &empty_prog));
            if i == 0 {
                assert!(evs.is_empty());
            } else {
                assert_eq!(evs.len(), 1);
                assert_eq!(evs[0].report.flat_check_ins, 0, "slow progress at check-in {i} must reset flat count");
                assert!(evs[0].stuck_reason.is_none());
            }
        }
    }

    #[test]
    fn a_ship_that_circles_without_getting_nearer_counts_as_standing_still() {
        let mut tracker = CheckInTracker::new();
        let goal = coordinator_goal(r#"[{"do": "flight", "to": "point", "point": [100000, 0, 0]}]"#);
        let limits = SafetyLimits::default();
        let empty_prog = HashMap::new();

        // 45 m around a point at 19 m/s, so that the ship happens to be nearer at each check-in than at the last one.
        let turns_rad_s = (16.0 * std::f64::consts::PI + 0.5) / 120.0;
        let mut flat = Vec::new();
        let mut stuck = None;
        for s in 0..=480u32 {
            let (sin, cos) = (std::f64::consts::PI + f64::from(s) * turns_rad_s).sin_cos();
            let now_ms = u64::from(s) * 1_000;
            let w = sample_world(now_ms, [40_000.0 + 45.0 * cos, 45.0 * sin, 0.0], 2.7, 50.0);
            for ev in tracker.tick(std::slice::from_ref(&goal), &make_ctx(now_ms, &w, &limits, false, &empty_prog)) {
                flat.push(ev.report.flat_check_ins);
                stuck = ev.stuck_reason;
            }
        }
        // The first two minutes show how near the ship gets, and it never gets nearer.
        assert_eq!(flat, [0, 1, 2, 3]);
        assert!(stuck.is_some_and(|why| why.starts_with("stuck:")));
    }

    #[test]
    fn planned_wait_reports_end_time_and_active_cooling_past_5min_counts_as_progress() {
        let mut tracker = CheckInTracker::new();
        let goal = coordinator_goal(r#"[{"do": "flight", "to": "point", "point": [100000, 0, 0]}]"#);
        let limits = SafetyLimits::default();
        let empty_prog = HashMap::new();

        // t=0 baseline: internal 450 K.
        let w0 = sample_world(0, [0.0, 0.0, 0.0], 2.7, 450.0);
        assert!(tracker.tick(std::slice::from_ref(&goal), &make_ctx(0, &w0, &limits, true, &empty_prog)).is_empty());

        // t=120s: cooling (estimated wait capped at 300s -> anchored until 420s).
        let w120 = sample_world(120_000, [0.0, 0.0, 0.0], 2.7, 450.0);
        let ev1 = tracker.tick(std::slice::from_ref(&goal), &make_ctx(120_000, &w120, &limits, true, &empty_prog));
        assert_eq!(ev1.len(), 1);
        assert!(ev1[0].report.remaining.is_none());
        assert_eq!(ev1[0].report.wait_until_ms, Some(420_000));
        assert_eq!(ev1[0].report.flat_check_ins, 0);

        // t=240s: still before anchored 420s -> end time does not slide forward.
        let w240 = sample_world(240_000, [0.0, 0.0, 0.0], 2.7, 450.0);
        let ev2 = tracker.tick(std::slice::from_ref(&goal), &make_ctx(240_000, &w240, &limits, true, &empty_prog));
        assert_eq!(ev2[0].report.wait_until_ms, Some(420_000));
        assert_eq!(ev2[0].report.flat_check_ins, 0);

        // t=480s (> anchored 420s): hull is STILL actively cooling (450 K -> 400 K -> 350 K)
        // so k_left drops and never falsely trips stuck.
        let w480 = sample_world(480_000, [0.0, 0.0, 0.0], 2.7, 400.0);
        let ev3 = tracker.tick(std::slice::from_ref(&goal), &make_ctx(480_000, &w480, &limits, true, &empty_prog));
        assert!(ev3[0].report.wait_until_ms.is_none());
        assert_eq!(ev3[0].report.remaining_unit.as_deref(), Some("k_left"));
        assert_eq!(ev3[0].report.flat_check_ins, 0);

        let w600 = sample_world(600_000, [0.0, 0.0, 0.0], 2.7, 350.0);
        let ev4 = tracker.tick(std::slice::from_ref(&goal), &make_ctx(600_000, &w600, &limits, true, &empty_prog));
        assert_eq!(ev4[0].report.flat_check_ins, 0);

        // If cooling genuinely stalls at 350 K for 3 check-ins past the wait, it DOES trip stuck.
        let w720 = sample_world(720_000, [0.0, 0.0, 0.0], 2.7, 350.0);
        assert_eq!(tracker.tick(std::slice::from_ref(&goal), &make_ctx(720_000, &w720, &limits, true, &empty_prog))[0].report.flat_check_ins, 1);
        let w840 = sample_world(840_000, [0.0, 0.0, 0.0], 2.7, 350.0);
        assert_eq!(tracker.tick(std::slice::from_ref(&goal), &make_ctx(840_000, &w840, &limits, true, &empty_prog))[0].report.flat_check_ins, 2);
        let w960 = sample_world(960_000, [0.0, 0.0, 0.0], 2.7, 350.0);
        let ev7 = tracker.tick(&[goal], &make_ctx(960_000, &w960, &limits, true, &empty_prog));
        assert_eq!(ev7[0].report.flat_check_ins, 3);
        assert!(ev7[0].stuck_reason.is_some());
    }

    #[test]
    fn running_industry_matches_real_list_industry_name_and_active_states() {
        // Real list_industry JSON uses `name` (not `type_name`) and states "running"/"active"/"in_progress".
        let ind = json!({
            "modules": [
                {
                    "module_id": 4101u64,
                    "name": "Emergency Printer",
                    "kind": "printer",
                    "online": true,
                    "job": {
                        "job_id": 77,
                        "recipe_id": 233,
                        "state": "active",
                        "seconds_left": 180.0
                    }
                },
                {
                    "module_id": 4102u64,
                    "name": "Refinery",
                    "kind": "processor",
                    "online": true,
                    "job": {
                        "job_id": 88,
                        "recipe_id": 158,
                        "state": "in_progress",
                        "seconds_left": 95.0
                    }
                }
            ]
        });
        assert_eq!(
            running_industry_seconds_left(Some(&ind), Some("type:emergency printer")),
            Some((77, 180.0))
        );
        assert_eq!(
            running_industry_seconds_left(Some(&ind), Some("Emergency Printer")),
            Some((77, 180.0))
        );
        assert_eq!(
            running_industry_seconds_left(Some(&ind), Some("id:4102")),
            Some((88, 95.0))
        );
        assert_eq!(
            running_industry_seconds_left(Some(&ind), Some("type:refinery")),
            Some((88, 95.0))
        );
        assert_eq!(
            running_industry_seconds_left(Some(&ind), None),
            Some((77, 180.0))
        );
    }

    #[test]
    fn delegated_steps_measure_live_flight_harvest_and_multicast_progress() {
        let limits = SafetyLimits::default();
        let empty_prog = HashMap::new();

        // 1. Multi-cast laid_cast: flying to relay -> casting -> cast completed -> flying to next
        // relay never falsely trips stuck across 10 minutes.
        let mut tracker = CheckInTracker::new();
        let laid = coordinator_goal(
            r#"[{"do": "laid_cast", "along": ["R1", "R2"], "system": "DEST"}]"#,
        );
        let w = sample_world(0, [0.0, 0.0, 0.0], 2.7, 50.0);
        let mut fw = FlightWatch {
            position: Some([0.0, 0.0, 0.0]),
            flight_target: Some([50_000.0, 0.0, 0.0]),
            flight_target_arrival_m: 200.0,
            flight_target_seq: 1,
            ..FlightWatch::default()
        };
        let mut ctx = CheckInContext { flight_watch: Some(&fw), ..make_ctx(0, &w, &limits, false, &empty_prog) };
        assert!(tracker.tick(std::slice::from_ref(&laid), &ctx).is_empty());

        // t=120s: closer to relay 1 (30 km left).
        fw.position = Some([20_000.0, 0.0, 0.0]);
        ctx = CheckInContext { now_ms: 120_000, flight_watch: Some(&fw), ..make_ctx(120_000, &w, &limits, false, &empty_prog) };
        let ev1 = tracker.tick(std::slice::from_ref(&laid), &ctx);
        assert_eq!(ev1[0].report.flat_check_ins, 0);
        assert_eq!(ev1[0].report.remaining_unit.as_deref(), Some("flight_m_left"));

        // t=240s: actively casting (planned wait).
        fw.cast_under_way = true;
        fw.cast_phase_left_s = Some(60.0);
        fw.flight_target = None;
        ctx = CheckInContext { now_ms: 240_000, flight_watch: Some(&fw), ..make_ctx(240_000, &w, &limits, false, &empty_prog) };
        let ev2 = tracker.tick(std::slice::from_ref(&laid), &ctx);
        assert!(ev2[0].report.wait_until_ms.is_some());
        assert_eq!(ev2[0].report.flat_check_ins, 0);

        // t=360s: cast 1 landed, now flying to relay 2 (new leg seq 2).
        fw.cast_under_way = false;
        fw.cast_phase_left_s = None;
        fw.casts_completed = 1;
        fw.position = Some([0.0, 0.0, 0.0]);
        fw.flight_target = Some([60_000.0, 0.0, 0.0]);
        fw.flight_target_seq = 2;
        ctx = CheckInContext { now_ms: 360_000, flight_watch: Some(&fw), ..make_ctx(360_000, &w, &limits, false, &empty_prog) };
        let ev3 = tracker.tick(std::slice::from_ref(&laid), &ctx);
        assert_eq!(ev3[0].report.flat_check_ins, 0);

        // t=480s: closer to relay 2 (35 km left).
        fw.position = Some([25_000.0, 0.0, 0.0]);
        ctx = CheckInContext { now_ms: 480_000, flight_watch: Some(&fw), ..make_ctx(480_000, &w, &limits, false, &empty_prog) };
        let ev4 = tracker.tick(std::slice::from_ref(&laid), &ctx);
        assert_eq!(ev4[0].report.flat_check_ins, 0);

        // 2. Harvest: long approach -> mining Rock 1 -> flying to Rock 2 -> mining Rock 2 never
        // falsely trips stuck, while sitting flat on an empty rock DOES trip stuck.
        let mut htracker = CheckInTracker::new();
        let harvest = coordinator_goal(r#"[{"do": "harvest", "kind": "Spar", "stock": 1000.0}]"#);
        let cargo_0 = Arc::new(json!({"containers": [{"capacity": 500.0, "used": 0.0, "items": []}]}));
        let cargo_200 = Arc::new(json!({"containers": [{"capacity": 500.0, "used": 100.0, "items": [{"name": "Spar", "quantity": 200.0}]}]}));
        let mut hfw = FlightWatch {
            position: Some([0.0, 0.0, 0.0]),
            flight_target: Some([30_000.0, 0.0, 0.0]),
            flight_target_arrival_m: 200.0,
            flight_target_seq: 1,
            latest_cargo: Some(Arc::clone(&cargo_0)),
            ..FlightWatch::default()
        };
        assert!(htracker.tick(std::slice::from_ref(&harvest), &CheckInContext { flight_watch: Some(&hfw), ..make_ctx(0, &w, &limits, false, &empty_prog) }).is_empty());

        // Approach progress: 30 km -> 15 km.
        hfw.position = Some([15_000.0, 0.0, 0.0]);
        let hev1 = htracker.tick(std::slice::from_ref(&harvest), &CheckInContext { now_ms: 120_000, flight_watch: Some(&hfw), ..make_ctx(120_000, &w, &limits, false, &empty_prog) });
        assert_eq!(hev1[0].report.flat_check_ins, 0);
        assert_eq!(hev1[0].report.remaining_unit.as_deref(), Some("flight_m_left"));

        // Arrived and mining Rock 1: 200 Spar aboard -> 800 kg left.
        hfw.position = Some([29_800.0, 0.0, 0.0]);
        hfw.mining_active = true;
        hfw.latest_cargo = Some(Arc::clone(&cargo_200));
        let hev2 = htracker.tick(std::slice::from_ref(&harvest), &CheckInContext { now_ms: 240_000, flight_watch: Some(&hfw), ..make_ctx(240_000, &w, &limits, false, &empty_prog) });
        assert_eq!(hev2[0].report.flat_check_ins, 0);
        assert_eq!(hev2[0].report.remaining_unit.as_deref(), Some("kg_left"));
        assert_eq!(hev2[0].report.remaining, Some(800.0));

        // Now stalled at 200 Spar for 3 check-ins -> STUCK!
        for i in 1..=3u64 {
            let t = 240_000 + i * 120_000;
            let hev = htracker.tick(std::slice::from_ref(&harvest), &CheckInContext { now_ms: t, flight_watch: Some(&hfw), ..make_ctx(t, &w, &limits, false, &empty_prog) });
            assert_eq!(hev[0].report.flat_check_ins, i as u32);
            assert_eq!(hev[0].stuck_reason.is_some(), i == 3);
        }
    }

    #[test]
    fn mission_overrides_replace_defaults_and_opt_in_stacked_missions() {
        let mut tracker = CheckInTracker::new();
        let steps = parse_mission_str(r#"[{"do": "flight", "to": "point", "point": [100000, 0, 0]}]"#).unwrap();
        let mut goal = mission_to_active_goal("stacked-1", 2, "sha", &steps).unwrap();
        // Stacked mission without overrides stays free of any generic timer.
        assert!(!is_coordinator_goal(&goal, false));
        // Explicit overrides opt in even stacked missions (order_id = None).
        goal.check_in_every_s = Some(30.0);
        goal.stuck_after_check_ins = Some(2);
        assert!(is_coordinator_goal(&goal, false));

        let limits = SafetyLimits::default();
        let empty_prog = HashMap::new();

        let w0 = sample_world(0, [0.0, 0.0, 0.0], 2.7, 50.0);
        assert!(tracker.tick(std::slice::from_ref(&goal), &make_ctx(0, &w0, &limits, false, &empty_prog)).is_empty());

        let w30 = sample_world(30_000, [0.0, 0.0, 0.0], 2.7, 50.0);
        let ev1 = tracker.tick(std::slice::from_ref(&goal), &make_ctx(30_000, &w30, &limits, false, &empty_prog));
        assert_eq!(ev1.len(), 1);
        assert_eq!(ev1[0].report.flat_check_ins, 1);
        assert_eq!(ev1[0].report.check_in_every_s, 30.0);
        assert_eq!(ev1[0].report.stuck_after_check_ins, 2);
        assert!(ev1[0].stuck_reason.is_none());

        let w60 = sample_world(60_000, [0.0, 0.0, 0.0], 2.7, 50.0);
        let ev2 = tracker.tick(&[goal], &make_ctx(60_000, &w60, &limits, false, &empty_prog));
        assert_eq!(ev2.len(), 1);
        assert_eq!(ev2[0].report.flat_check_ins, 2);
        assert!(ev2[0].stuck_reason.is_some());
    }

    #[test]
    fn standalone_local_script_without_overrides_or_responder_has_no_generic_timer() {
        let steps = parse_mission_str(r#"[{"do": "flight", "to": "point", "point": [100000, 0, 0]}]"#).unwrap();
        let mut local_goal = mission_to_active_goal("local-1", 2, "sha", &steps).unwrap();
        local_goal.order_id = Some("local-1#1".into());
        local_goal.script_id = Some("my-local-script".into());
        assert!(!is_coordinator_goal(&local_goal, false));
        assert!(is_coordinator_goal(&local_goal, true));
    }

    #[test]
    fn safety_intervention_hold_reports_wait_reason_without_tripping_stuck_and_resumes_when_cleared() {
        let mut tracker = CheckInTracker::new();
        let goal = coordinator_goal(r#"[{"do": "shield", "up": false}]"#);
        let limits = SafetyLimits::default();
        let empty_prog = HashMap::new();
        let mut held = HashSet::new();
        held.insert(goal.id.clone());

        fn mk<'a>(
            now_ms: u64,
            world: &'a ArbiterWorld,
            limits: &'a SafetyLimits,
            script_progress_left: &'a HashMap<String, f64>,
            safety_held_goals: &'a HashSet<String>,
        ) -> CheckInContext<'a> {
            CheckInContext {
                now_ms,
                world,
                limits,
                is_parking: false,
                cached_cargo: None,
                cached_industry: None,
                flight_watch: None,
                script_progress_left,
                active_script_sleep: None,
                safety_held_goals,
                has_responder: false,
            }
        }

        let w0 = sample_world(0, [0.0, 0.0, 0.0], 2.7, 50.0);
        assert!(tracker.tick(std::slice::from_ref(&goal), &mk(0, &w0, &limits, &empty_prog, &held)).is_empty());

        // 5 consecutive check-ins (10 minutes) under safety_intervention hold must never trip stuck.
        for i in 1..=5u64 {
            let t = i * 120_000;
            let w = sample_world(t, [0.0, 0.0, 0.0], 2.7, 50.0);
            let evs = tracker.tick(std::slice::from_ref(&goal), &mk(t, &w, &limits, &empty_prog, &held));
            assert_eq!(evs.len(), 1);
            assert_eq!(evs[0].report.wait_reason.as_deref(), Some("safety_intervention"));
            assert_eq!(evs[0].report.wait_until_ms, None);
            assert_eq!(evs[0].report.flat_check_ins, 0);
            assert!(evs[0].stuck_reason.is_none(), "check-in {i} must not trip stuck while safety-held");
        }

        // Once the safety hold clears, an unblocked step that stays stalled still trips stuck after 3 flat check-ins.
        held.clear();
        // Check-in 6 establishes baseline after hold clears (flat=0).
        let w6 = sample_world(6 * 120_000, [0.0, 0.0, 0.0], 2.7, 50.0);
        let ev6 = tracker.tick(std::slice::from_ref(&goal), &mk(6 * 120_000, &w6, &limits, &empty_prog, &held));
        assert_eq!(ev6[0].report.wait_reason, None);
        assert_eq!(ev6[0].report.flat_check_ins, 0);
        assert!(ev6[0].stuck_reason.is_none());

        for (step_idx, flat) in [(7u64, 1u32), (8, 2), (9, 3)] {
            let t = step_idx * 120_000;
            let w = sample_world(t, [0.0, 0.0, 0.0], 2.7, 50.0);
            let evs = tracker.tick(std::slice::from_ref(&goal), &mk(t, &w, &limits, &empty_prog, &held));
            assert_eq!(evs[0].report.flat_check_ins, flat);
            assert_eq!(evs[0].stuck_reason.is_some(), flat >= 3);
        }
    }
}
