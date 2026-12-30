//! The ship's printers and refineries while a step has the ship.
//!
//! Missions that only craft share the stack with one that flies. A step can keep the daemon's loop for minutes, and a
//! job that is done meanwhile would wait that long to be collected, and the next one to be started. [`MachineWork`]
//! does both beside the step, and has [Debris refined](crate::refine) while the step only waits.

use crate::arbiter::{
    ActiveGoal, ArbiterState, ArbiterWorld, CollectMode, GoalFailure, GoalKind, GoalTick,
    IndustryJobState, IndustrySlot, Outcome, ShipCommand, StackWatch, arbitrate, book_craft,
    book_jobs_gone, clear_goal_in_flight, current_step, log_order, mark_goal_in_flight,
    parse_industry_slots, retire, skip_oversized_finish_orders,
};
use crate::daemon::{DaemonStatus, EventSignals, now_ms};
use crate::exec::dock::{free_room_m3, room_needed_m3};
use crate::exec::pace::Refusals;
use crate::fuel::compute_fuel_headroom;
use crate::fuel_print::{FUEL_PRINT, RecipeCache, ensure_mission_recipes, fuel_printer_module_id, fuel_printing};
use crate::refine::{REFINING, REFUSED_FOR, refining};
use crate::runner::RunOptions;
use crate::safety::{SafetySnapshot, read_safety_snapshot};
use crate::under_way::{Order, UnderWay, danger_meanwhile, usual_s};
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::future::{Future, pending, poll_fn};
use std::pin::pin;
use std::task::Poll;
use std::time::Duration;
use tokio::time::{Instant, sleep, sleep_until, timeout};

// Periodic FOLLOW_STACK watcher tick inside tokio::select! alongside event/machine branches.
#[allow(clippy::disallowed_methods)]
async fn follow_stack_tick() {
    sleep(FOLLOW_STACK).await;
}

/// The event that tells of a finished job.
const JOB_READY: &str = "industry_job_ready";
/// The event that tells of the end of a cast.
const LANDED: &str = "cast_arrived";
/// Time after which the machines are looked at without that event, and an order that was refused is tried again.
pub(crate) const LOOK_AGAIN: Duration = Duration::from_secs(30);
/// How often the stack file is looked at for a change.
const FOLLOW_STACK: Duration = Duration::from_secs(1);

/// The goals and the machines while a step has the ship.
pub(crate) struct MachineWork<'a> {
    pub operations: &'a mut crate::telemetry::Operations,
    pub state: &'a mut ArbiterState,
    pub failures: &'a mut HashMap<String, GoalFailure>,
    pub slots: &'a mut HashMap<String, IndustrySlot>,
    pub stack: &'a mut StackWatch,
    pub status: &'a mut DaemonStatus,
    pub outcome: Option<&'a mut Outcome>,
    /// The goal that the step belongs to.
    pub flying: &'a str,
    /// True when `flying` is a script order, so owner stack eviction inside `beside` cancels it promptly.
    pub flying_is_script: bool,
    /// What the daemon saw before the step.
    pub world: &'a ArbiterWorld,
    /// Whether the daemon wants the Emergency Printer for fuel.
    pub wants_fuel: bool,
    /// Whether this loop is the daemon (not a one-shot `gmind run`), so background fuel stock runs.
    pub daemon: bool,
    /// Cached mission craft recipes so stock fuel printing preserves their inputs.
    pub recipes: &'a mut RecipeCache,
    /// What the game has refused to refine or print.
    pub refusals: &'a mut Refusals,
    pub options: &'a RunOptions,
    pub signals: &'a EventSignals,
    /// How many stacks were in the hold before the step.
    pub stacks: usize,
    /// Optional script IPC spool so `CancelOrder`, `Heartbeat`, `Poll`, and cached `See("ship")`
    /// requests are answered promptly while a foreground step runs.
    pub script_ipc: Option<&'a crate::script_ipc::ScriptIpcPaths>,
    /// Pre-built `see("ship")` snapshot from the last observe tick.
    pub see_ship: Option<Value>,
    /// Shared expected-state mismatch tracker (`decision/step_mismatch`) checked every second
    /// while a foreground step runs.
    pub step_mismatch: &'a mut crate::session::StepMismatchTracker,
    /// Latest cached `list_modules` snapshot for diagnosing thruster/beam mismatches.
    pub cached_modules: Option<&'a Value>,
}

/// Answers non-blocking script IPC requests (`CancelOrder`, `Heartbeat`, `Poll`, and cached
/// `See("ship")`) without waiting for a foreground step or safety escape to finish. Returns true
/// if `state` changed and was saved.
pub(crate) fn service_beside_script_ipc(
    ipc: &crate::script_ipc::ScriptIpcPaths,
    state: &mut ArbiterState,
    failures: &mut HashMap<String, GoalFailure>,
    see_ship: Option<&Value>,
    under_way: Option<&mut Option<UnderWay>>,
) -> bool {
    use crate::script_ipc::{OrderOutcome, ScriptRequest, ScriptResponse};
    let envelopes = ipc.drain_beside_requests();
    if envelopes.is_empty() {
        return false;
    }
    let current_ms = now_ms();
    let mut dirty = false;
    let mut under_way = under_way;
    for env in envelopes {
        let resp = match env.request {
            ScriptRequest::See { .. } => match see_ship {
                Some(data) => ScriptResponse::Seen { data: data.clone() },
                None => ScriptResponse::Error {
                    reason: "execution_error".to_owned(),
                    text: "ship snapshot not yet available".to_owned(),
                },
            },
            ScriptRequest::Heartbeat { script_id, claim_seq, .. } => {
                if let Some(claim) = state.script_claim.as_mut()
                    && claim.script_id == script_id
                    && claim_seq.is_none_or(|s| s == claim.claim_seq)
                {
                    claim.last_seen_ms = current_ms;
                    dirty = true;
                    ScriptResponse::HeartbeatOk { claim_seq: Some(claim.claim_seq) }
                } else if state.evicted_scripts.contains(&script_id) {
                    ScriptResponse::Evicted {
                        reason: "script claim was evicted".to_owned(),
                    }
                } else {
                    ScriptResponse::HeartbeatOk { claim_seq: None }
                }
            }
            ScriptRequest::Poll { script_id, claim_seq, order_id } => {
                if let Some(claim) = state.script_claim.as_mut()
                    && claim.script_id == script_id
                    && claim_seq.is_none_or(|s| s == claim.claim_seq)
                {
                    claim.last_seen_ms = current_ms;
                    dirty = true;
                }
                let seq = state
                    .script_claim
                    .as_ref()
                    .filter(|c| c.script_id == script_id)
                    .map(|c| c.claim_seq);
                if let Some(outcome) = state.order_outcomes.get(&order_id).cloned() {
                    ScriptResponse::Outcome { outcome, claim_seq: seq }
                } else if let Some(goal) = state
                    .goals
                    .iter()
                    .find(|g| g.order_id.as_deref() == Some(order_id.as_str()))
                {
                    ScriptResponse::Pending {
                        order_id,
                        step: goal.steps_done(),
                        claim_seq: seq,
                    }
                } else if state.pruned_order_ids.contains(&order_id) {
                    ScriptResponse::Outcome {
                        outcome: OrderOutcome::refused(
                            order_id,
                            "order_pruned",
                            "order was previously recorded and its outcome was pruned past retention cap",
                            -1,
                        ),
                        claim_seq: None,
                    }
                } else if state.evicted_scripts.contains(&script_id) {
                    ScriptResponse::Evicted {
                        reason: "script claim was evicted".to_owned(),
                    }
                } else {
                    ScriptResponse::Outcome {
                        outcome: OrderOutcome::refused(
                            order_id,
                            "order_unknown",
                            "daemon has never seen this order_id",
                            -1,
                        ),
                        claim_seq: None,
                    }
                }
            }
            ScriptRequest::CancelOrder { script_id, claim_seq, order_id } => {
                let (cancel_outcome, _was_fg, changed) =
                    state.cancel_script_order(&script_id, &order_id);
                if changed {
                    dirty = true;
                    failures.retain(|id, _| state.goals.iter().any(|g| g.id == *id));
                    if let Some(uw) = under_way.as_mut()
                        && uw.as_ref().is_some_and(|u| {
                            u.order.options.is_script_order
                                && !state.goals.iter().any(|g| g.id == u.order.win.goal_id)
                        })
                    {
                        **uw = None;
                    }
                }
                let seq = state
                    .script_claim
                    .as_ref()
                    .filter(|c| c.script_id == script_id)
                    .map(|c| c.claim_seq)
                    .or(claim_seq);
                ScriptResponse::Outcome {
                    outcome: cancel_outcome,
                    claim_seq: seq,
                }
            }
            _ => continue,
        };
        let _ = ipc.write_response(&env.req_id, &resp);
    }
    if dirty {
        let _ = state.save();
    }
    dirty
}

/// Answers all script IPC requests while the ship is in a confirmed death/respawn phase
/// (`dying`, `death_screen`, `choosing_location`):
/// - `See("ship")` returns the cached dead-ship snapshot (`ship_lost: true`, `respawn_phase`).
/// - `Poll` returns the recorded `ship_lost` outcome (or `order_unknown`).
/// - `Fly` is immediately refused with `ship_lost` instead of hanging until IPC timeout.
/// - `Heartbeat` evicts any sleeping script that still thinks it holds the dead ship's claim.
/// - `Release` / `CancelOrder` succeed immediately.
pub(crate) fn service_dead_ship_script_ipc(
    ipc: &crate::script_ipc::ScriptIpcPaths,
    state: &mut ArbiterState,
    failures: &mut HashMap<String, GoalFailure>,
    see_ship: Option<&Value>,
    phase: &str,
) -> bool {
    use crate::script_ipc::{OrderOutcome, ScriptRequest, ScriptResponse, record_outcome_tracked};
    let envelopes = ipc.drain_requests();
    if envelopes.is_empty() {
        return false;
    }
    let mut dirty = false;
    for env in envelopes {
        let resp = match env.request {
            ScriptRequest::See { what } if what == "ship" => match see_ship {
                Some(data) => ScriptResponse::Seen { data: data.clone() },
                None => ScriptResponse::Seen {
                    data: json!({
                        "in_space": false,
                        "docked": false,
                        "ship_lost": true,
                        "respawn_phase": phase,
                        "mode": "Respawn",
                        "escaping": false,
                    }),
                },
            },
            ScriptRequest::See { what } => ScriptResponse::Error {
                reason: "ship_lost".to_owned(),
                text: format!("ship_lost: cannot see({what}) while ship is lost (respawn phase: {phase})"),
            },
            ScriptRequest::Heartbeat { claim_seq, .. } => {
                if claim_seq.is_some() {
                    ScriptResponse::Evicted {
                        reason: format!("ship_lost: ship lost (respawn phase: {phase})"),
                    }
                } else {
                    ScriptResponse::HeartbeatOk { claim_seq: None }
                }
            }
            ScriptRequest::Release { script_id, .. } => {
                if state
                    .script_claim
                    .as_ref()
                    .is_some_and(|c| c.script_id == script_id)
                {
                    state.script_claim = None;
                    dirty = true;
                }
                ScriptResponse::Released
            }
            ScriptRequest::Poll { order_id, .. } => {
                if let Some(outcome) = state.order_outcomes.get(&order_id).cloned() {
                    ScriptResponse::Outcome { outcome, claim_seq: None }
                } else if state.pruned_order_ids.contains(&order_id) {
                    ScriptResponse::Outcome {
                        outcome: OrderOutcome::refused(
                            order_id,
                            "order_pruned",
                            "order was previously recorded and its outcome was pruned past retention cap",
                            -1,
                        ),
                        claim_seq: None,
                    }
                } else {
                    ScriptResponse::Outcome {
                        outcome: OrderOutcome::refused(
                            order_id,
                            "ship_lost",
                            format!("ship lost (respawn phase: {phase})"),
                            -1,
                        ),
                        claim_seq: None,
                    }
                }
            }
            ScriptRequest::CancelOrder { script_id, order_id, .. } => {
                let (cancel_outcome, _was_fg, changed) =
                    state.cancel_script_order(&script_id, &order_id);
                if changed {
                    dirty = true;
                    failures.retain(|id, _| state.goals.iter().any(|g| g.id == *id));
                }
                ScriptResponse::Outcome {
                    outcome: cancel_outcome,
                    claim_seq: None,
                }
            }
            ScriptRequest::Fly { order_id, .. } => {
                if let Some(outcome) = state.order_outcomes.get(&order_id).cloned() {
                    ScriptResponse::Outcome { outcome, claim_seq: None }
                } else {
                    let outcome = OrderOutcome::refused(
                        &order_id,
                        "ship_lost",
                        format!("ship lost (respawn phase: {phase})"),
                        -1,
                    );
                    record_outcome_tracked(
                        &mut state.order_outcomes,
                        &mut state.pruned_order_ids,
                        outcome.clone(),
                    );
                    dirty = true;
                    ScriptResponse::Outcome { outcome, claim_seq: None }
                }
            }
            ScriptRequest::EvictPrefix { prefix, reason, text } => {
                if state
                    .script_claim
                    .as_ref()
                    .is_some_and(|c| c.script_id.starts_with(&prefix))
                {
                    let _ = state.evict_script_claim(&reason, &text);
                    dirty = true;
                }
                let mut evicted_goals = Vec::new();
                state.goals.retain(|g| {
                    let matches = g
                        .script_id
                        .as_deref()
                        .is_some_and(|s| s.starts_with(&prefix))
                        || g.order_id
                            .as_deref()
                            .is_some_and(|o| o.starts_with(&prefix));
                    if matches {
                        evicted_goals.push(g.clone());
                        false
                    } else {
                        true
                    }
                });
                for g in evicted_goals {
                    dirty = true;
                    if let Some(sid) = g.script_id.clone() {
                        crate::script_ipc::remember_evicted(&mut state.evicted_scripts, sid);
                    }
                    if let Some(oid) = g.order_id.as_deref() {
                        record_outcome_tracked(
                            &mut state.order_outcomes,
                            &mut state.pruned_order_ids,
                            OrderOutcome::refused(oid, &reason, text.clone(), g.steps_done() as i64),
                        );
                    }
                }
                ScriptResponse::Released
            }
        };
        let _ = ipc.write_response(&env.req_id, &resp);
    }
    if dirty {
        let _ = state.save();
    }
    dirty
}

/// How a step ended, and what the machines did meanwhile.
pub(crate) struct Flown<T> {
    /// `None` when a script step was evicted by an owner stack takeover while running.
    pub step: Option<T>,
    /// The goals that got nothing done, because the game refused their order or a connection for it.
    pub refused: HashSet<String>,
    /// What the hooks are to be told of the goals that were finished. A hook would hold up the step.
    pub done: Vec<Value>,
    /// The order that the game has not answered yet.
    pub under_way: Option<UnderWay>,
}

impl MachineWork<'_> {
    /// Sees `step` through, and meanwhile gives the machines their orders, one at a time and each on a connection that is
    /// opened for it beside `other`, because the step needs its own and the game closes one that is idle for 30 s. The
    /// game's client holds an order to fly back until one to a machine is answered, which can take seconds, so none goes
    /// out while a Leap or an escape is under way, once something has attacked the ship until a cast has taken it away
    /// from there, or while the players around it could kill it before it got away after that. What the stack file gains
    /// or loses meanwhile counts at once, but for the step's own goal.
    pub async fn beside<T>(self, step: impl Future<Output = T>, other: Option<&impl GhostClient>) -> Flown<T> {
        let Self {
            operations, state, failures, slots, stack, status, mut outcome, flying, flying_is_script, world, wants_fuel, daemon, recipes, refusals,
            options, signals, stacks, script_ipc, see_ship, step_mismatch, cached_modules,
        } = self;
        let mut step = pin!(step);
        // The step looks out for other ships itself, and a job goes on wherever the ship goes.
        let mut world = ArbiterWorld { ship_is_busy: true, craft_held_reason: None, ..world.clone() };
        let mut refused: HashMap<String, Instant> = HashMap::new();
        let (mut attacked, mut done, mut seen) = (false, Vec::new(), 0);
        // Only what happens from now on counts.
        let _ = timeout(Duration::ZERO, signals.feed.next(&mut seen, &[])).await;
        let (mut under_way, mut look_at) = (None::<UnderWay>, Instant::now());
        let throws_out = state.goals.iter().any(|goal| goal.id == flying && goal.throws_out());
        let keeps_fuel = daemon
            && options.overlay.fuel.effective_auto_print()
            && options.overlay.fuel.effective_keep_ready_kg().is_some();
        let (mut refines, mut stocks_fuel, mut last_free_m3) = (false, false, None);
        let ended = loop {
            let may_refine = refusals.waits_for_room(REFINING) || refusals.allow(REFINING, REFUSED_FOR, last_free_m3);
            let is_time = throws_out && signals.only_waits() && may_refine;
            let may_fuel = refusals.waits_for_room(FUEL_PRINT) || refusals.allow(FUEL_PRINT, REFUSED_FOR, last_free_m3);
            let is_fuel_time = keeps_fuel && signals.only_waits() && may_fuel;
            // Something can have come aboard since the last time.
            if (is_time && !refines) || (is_fuel_time && !stocks_fuel) {
                look_at = Instant::now();
            }
            (refines, stocks_fuel) = (is_time, is_fuel_time);
            let is_wanted = under_way.is_none()
                && !attacked
                && (refines || stocks_fuel || state.goals.iter().any(needs_only_a_machine));
            let is_due = async {
                sleep_until(look_at).await;
                // Only the step changes this, and whenever the step goes on, this is looked at again.
                poll_fn(|_| if signals.needs_answers() { Poll::Pending } else { Poll::Ready(()) }).await;
            };
            let answer = async {
                match &mut under_way {
                    Some(out) => out.answer().await,
                    None => pending().await,
                }
            };
            tokio::select! {
                biased;
                ended = &mut step => break Some(ended),
                event = signals.feed.next(&mut seen, &[JOB_READY, LANDED]) => {
                    match event["event"].as_str() {
                        Some(JOB_READY) => {}
                        // Whoever attacked the ship has stayed behind.
                        Some(LANDED) => attacked = false,
                        _ => attacked = true,
                    }
                    look_at = Instant::now();
                    continue;
                }
                answer = answer => {
                    let Some(UnderWay { order: Order { win, action, .. }, .. }) = under_way.take() else { continue };
                    clear_goal_in_flight(&mut state.goals, &win.goal_id);
                    if let Some(action) = action { action.finish(&answer); }
                    match answer {
                        Ok(found) => {
                            if let Some(outcome) = &mut outcome {
                                outcome.found(&win.goal_id, &found);
                            }
                            book_craft(state, slots, &win, &found, options);
                            failures.remove(&win.goal_id);
                            if matches!(win.goal_id.as_str(), REFINING | FUEL_PRINT) {
                                refusals.forget(&win.goal_id);
                            }
                        }
                        Err(error) => {
                            let text = format!("{error:#}");
                            if let Some(sink) = &options.log {
                                let what = json!({"goal_id": win.goal_id, "error": text});
                                sink.write("decision", "craft_refused", what);
                            }
                            if matches!(win.goal_id.as_str(), REFINING | FUEL_PRINT) {
                                let needs = matches!(win.command, ShipCommand::CollectCraft { .. })
                                    .then(|| room_needed_m3(&text))
                                    .flatten();
                                match needs {
                                    Some(needs_m3) => refusals.note_room(&win.goal_id, needs_m3, last_free_m3),
                                    None => refusals.note(&win.goal_id),
                                }
                                if !state.goals.iter().any(needs_only_a_machine) {
                                    let _ = state.save();
                                    look_at = Instant::now() + LOOK_AGAIN;
                                    continue;
                                }
                            } else if let ShipCommand::CollectCraft {
                                ref machine_key,
                                collect_mode: CollectMode::DeliverSection,
                                ..
                            } = win.command
                                && skip_oversized_finish_orders(
                                    state,
                                    slots,
                                    &win.goal_id,
                                    machine_key,
                                    &text,
                                    options,
                                )
                            {
                                failures.remove(&win.goal_id);
                            } else {
                                operations.retry(&win.goal_id, &text, 1);
                                refused.insert(win.goal_id, Instant::now());
                            }
                        }
                    }
                    let _ = state.save();
                    look_at = Instant::now();
                    continue;
                }
                () = is_due, if is_wanted => {}
                () = follow_stack_tick() => {
                    let changes = stack.follow(state, failures, status, Some(flying), options);
                    if let Some(ipc) = script_ipc {
                        service_beside_script_ipc(
                            ipc,
                            state,
                            failures,
                            see_ship.as_ref(),
                            Some(&mut under_way),
                        );
                    }
                    operations.sync(&mut state.goals, options.log.as_ref(), false);
                    if let Some(log) = &options.log {
                        let now = now_ms();
                        operations.sample_beside(
                            log,
                            flying,
                            state.owner_held,
                            options.limits.sunlit_k,
                            now,
                        );
                        if let Some(goal) = state.goals.iter().find(|g| g.id == flying) {
                            let fw = log.flight_watch();
                            let last_err = failures.get(flying).map(|f| f.error.as_str());
                            if let Some(payload) = step_mismatch.observe_beside(
                                goal,
                                &fw,
                                now,
                                options.limits.sunlit_k,
                                operations.is_waiting(flying),
                                signals.is_cloaked(),
                                state.owner_held,
                                cached_modules,
                                last_err,
                                Instant::now(),
                            ) {
                                options.log_decision("step_mismatch", payload);
                            }
                        }
                    }
                    if !changes.is_empty() {
                        look_at = Instant::now();
                    }
                    if let Some(outcome) = &mut outcome {
                        outcome.reloads.extend(changes);
                    }
                    if flying_is_script && !state.goals.iter().any(|g| g.id == flying) {
                        // Evicted by owner stack takeover or cancelled by CancelOrder; cancel promptly.
                        if under_way.as_ref().is_some_and(|u| u.order.win.goal_id == flying) {
                            under_way = None;
                        }
                        break None;
                    }
                    continue;
                }
            }
            let looked = tokio::select! {
                biased;
                ended = &mut step => break Some(ended),
                looked = look_at_machines(other, refines || stocks_fuel, options) => looked,
            };
            look_at = Instant::now() + LOOK_AGAIN;
            let Some((mut client, now, hold, snap)) = looked else {
                let goals = state.goals.iter().filter(|goal| needs_only_a_machine(goal));
                refused.extend(goals.map(|goal| (goal.id.clone(), Instant::now())));
                continue;
            };
            *slots = now;
            book_jobs_gone(state, slots, options);
            (world.industry, world.now_ms) = (slots.clone(), now_ms());
            if wants_fuel && let Some(own_id) = fuel_printer_module_id(state, slots) {
                for slot in world.industry.values_mut().filter(|slot| &slot.module_id == own_id) {
                    slot.state = IndustryJobState::Running;
                }
            }
            let (mut orders, mut finished) = (Vec::new(), Vec::new());
            // The step may have gone on during the look.
            if (refines || stocks_fuel) && signals.only_waits() {
                last_free_m3 = free_room_m3(&hold);
            }
            if refines && signals.only_waits() {
                let mut wanted = refining(state, slots, &hold);
                for order in &wanted {
                    if !matches!(order.command, ShipCommand::CollectCraft { .. }) {
                        refusals.forget_room(REFINING);
                    }
                }
                wanted.retain(|_| refusals.allow(REFINING, REFUSED_FOR, last_free_m3));
                orders.extend(wanted);
            }
            if stocks_fuel && signals.only_waits() && let Some(fuel_kg) = snap.fuel {
                ensure_mission_recipes(&mut client, state, slots, &hold, recipes).await;
                let policy = &options.overlay.fuel;
                let casts = policy.estimate_return_casts(snap.solar_system_id, snap.position, false);
                let headroom = compute_fuel_headroom(
                    fuel_kg,
                    Some(&hold),
                    policy.effective_per_cast_kg(),
                    casts,
                    policy.effective_escape_reserve_kg(),
                );
                if let Some(order) = fuel_printing(state, slots, fuel_kg, &hold, &headroom, policy, recipes, true, None, None, false) {
                    if !matches!(order.command, ShipCommand::CollectCraft { .. }) {
                        refusals.forget_room(FUEL_PRINT);
                    }
                    if refusals.allow(FUEL_PRINT, REFUSED_FOR, last_free_m3) {
                        orders.push(order);
                    }
                }
            }
            for (idx, goal) in state.goals.iter_mut().enumerate() {
                let previous = goal.steps_done();
                let told = match &mut outcome {
                    Some(outcome) => outcome.tick(goal, &world),
                    None => goal.tick(&world),
                };
                if goal.id != flying { operations.tick(goal, previous, &told, &world); }
                match told {
                    GoalTick::Propose(wanted) => {
                        if refused.get(&goal.id).is_none_or(|at| at.elapsed() >= LOOK_AGAIN) {
                            orders.extend(wanted);
                        }
                    }
                    GoalTick::Done => finished.push(idx),
                    GoalTick::Blocked(_) | GoalTick::Held(_) | GoalTick::Failed(_) => {}
                }
            }
            if !finished.is_empty() {
                done.extend(finished.into_iter().rev().map(|idx| retire(state, idx, status, options)));
                let _ = state.save();
            }
            if let Some(log) = &options.log {
                operations.snapshot(log, "Mission", &world, None);
            }
            let mut held = Vec::new();
            let win = arbitrate(orders, &HashSet::new()).into_iter().find(|win| {
                let mut eff_limits = options.limits.clone();
                if let Some(limit) = state
                    .goals
                    .iter()
                    .find(|g| g.id == win.goal_id)
                    .and_then(|g| g.max_death_chance)
                {
                    eff_limits.max_death_chance = limit;
                }
                let why = danger_meanwhile(&snap, &eff_limits, usual_s(win, stacks));
                held.extend(why.iter().map(|why| format!("{}: {why}", win.goal_id)));
                why.is_none()
            });
            if !held.is_empty() {
                options.log_decision("held", json!({"goals": held}));
            }
            let Some(win) = win else { continue };
            look_at = Instant::now();
            // A Leap can have begun since.
            if !signals.needs_answers() {
                log_order(&state.goals, &win, options);
                mark_goal_in_flight(&mut state.goals, &win);
                let _ = state.save();
                let action = options.log.as_ref().map(|log| operations.begin(&win, log));
                under_way = Some(UnderWay::new(Order::new(win, options.clone(), action), &world, 0.0, client));
            }
        };
        Flown { step: ended, refused: refused.into_keys().collect(), done, under_way }
    }
}

/// Whether a goal is at a step that takes nothing but a machine.
pub(crate) fn needs_only_a_machine(goal: &ActiveGoal) -> bool {
    matches!(current_step(&goal.goal), Some(GoalKind::CraftOrder { .. } | GoalKind::FinishOrders { .. }))
}

/// Looks at the machines, into the hold if asked to, and at the ship, because the step may have brought it near others,
/// on a connection of its own, which an order can then go out on.
async fn look_at_machines<C: GhostClient>(
    other: Option<&C>,
    into_the_hold: bool,
    options: &RunOptions,
) -> Option<(C::Beside, HashMap<String, IndustrySlot>, Value, SafetySnapshot)> {
    let mut client = other?.beside().await.ok()?;
    let machines = client.call("list_industry", json!({})).await.ok()?;
    let hold = if into_the_hold { client.call("list_cargo", json!({})).await.ok()? } else { Value::Null };
    let snap = read_safety_snapshot(&mut client, &options.limits).await.ok()?;
    Some((client, parse_industry_slots(&machines), hold, snap))
}
