//! The ship's printers and refineries while a step has the ship.
//!
//! Missions that only craft share the stack with one that flies. A step can keep the daemon's loop for minutes, and a
//! job that is done meanwhile would wait that long to be collected, and the next one to be started. [`MachineWork`]
//! does both beside the step.

use crate::arbiter::{
    ActiveGoal, ArbiterState, ArbiterWorld, CommandProposal, FUEL_PRINTER, GoalFailure, GoalKind, GoalTick,
    IndustryJobState, IndustrySlot, Outcome, StackWatch, arbitrate, book_craft, book_jobs_gone, current_step,
    execute_arbiter_command, find_slot, log_order, parse_industry_slots, retire,
};
use crate::daemon::{DaemonStatus, EventSignals, now_ms};
use crate::runner::RunOptions;
use anyhow::Result;
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::future::{Future, poll_fn};
use std::pin::pin;
use std::task::Poll;
use std::time::Duration;
use tokio::time::{Instant, sleep, sleep_until, timeout};

/// The event that tells of a finished job.
const JOB_READY: &str = "industry_job_ready";
/// Time after which the machines are looked at without that event, and an order that was refused is tried again.
const LOOK_AGAIN: Duration = Duration::from_secs(30);
/// How often the stack file is looked at for a change.
const FOLLOW_STACK: Duration = Duration::from_secs(1);

/// The goals and the machines while a step has the ship.
pub(crate) struct MachineWork<'a> {
    pub state: &'a mut ArbiterState,
    pub failures: &'a mut HashMap<String, GoalFailure>,
    pub slots: &'a mut HashMap<String, IndustrySlot>,
    pub stack: &'a mut StackWatch,
    pub status: &'a mut DaemonStatus,
    pub outcome: Option<&'a mut Outcome>,
    /// The goal that the step belongs to.
    pub flying: &'a str,
    /// What the daemon saw before the step.
    pub world: &'a ArbiterWorld,
    /// Whether the daemon wants the Emergency Printer for fuel.
    pub wants_fuel: bool,
    pub options: &'a RunOptions,
    pub signals: &'a EventSignals,
}

/// How a step ended, and what the machines did meanwhile.
pub(crate) struct Flown<T> {
    pub step: T,
    /// Whether the machines were looked at, so that orders for them from before the step are out of date.
    pub looked: bool,
    /// The goals that have had an order refused.
    pub refused: HashSet<String>,
    /// What the hooks are to be told of the goals that were finished. A hook would hold up the step.
    pub done: Vec<Value>,
}

/// What came of an order, and what the machines do after it.
#[derive(Default)]
struct Visit {
    order: Option<(CommandProposal, Result<Value>)>,
    slots: Option<HashMap<String, IndustrySlot>>,
}

impl MachineWork<'_> {
    /// Sees `step` through, and meanwhile gives the machines their orders, one at a time and each on a connection that
    /// `connect` opens for it, because the step needs its own and the game closes one that is idle for 30 s. The game
    /// answers nothing else for seconds while it serves a machine, so no order goes out while a Leap or an escape is
    /// under way, or once something has attacked the ship. What the stack file gains or loses meanwhile counts at once,
    /// but for the step's own goal.
    pub async fn beside<T, C: GhostClient>(
        self,
        step: impl Future<Output = T>,
        connect: &impl AsyncFn() -> Result<C>,
    ) -> Flown<T> {
        let Self { state, failures, slots, stack, status, mut outcome, flying, world, wants_fuel, options, signals } = self;
        let mut step = pin!(step);
        // The step looks out for other ships itself, and a job goes on wherever the ship goes.
        let mut world = ArbiterWorld { ship_is_busy: true, craft_held_reason: None, ..world.clone() };
        let mut refused: HashMap<String, Instant> = HashMap::new();
        let (mut looked, mut attacked, mut done, mut seen) = (false, false, Vec::new(), 0);
        // Only what happens from now on counts.
        let _ = timeout(Duration::ZERO, signals.feed.next(&mut seen, &[])).await;
        let (mut order, mut look_at) = (None, Instant::now());
        let ended = loop {
            let is_due = async {
                sleep_until(look_at).await;
                // Only the step changes this, and whenever the step goes on, this is looked at again.
                poll_fn(|_| if signals.needs_answers() { Poll::Pending } else { Poll::Ready(()) }).await;
            };
            tokio::select! {
                biased;
                ended = &mut step => break ended,
                event = signals.feed.next(&mut seen, &[JOB_READY]) => {
                    attacked |= event["event"] != JOB_READY;
                    look_at = Instant::now();
                    continue;
                }
                () = is_due, if !attacked && state.goals.iter().any(needs_only_a_machine) => {}
                () = sleep(FOLLOW_STACK) => {
                    let changes = stack.follow(state, failures, status, Some(flying), options);
                    if !changes.is_empty() {
                        (order, look_at) = (None, Instant::now());
                    }
                    if let Some(outcome) = &mut outcome {
                        outcome.reloads.extend(changes);
                    }
                    continue;
                }
            }
            if let Some(order) = &order {
                log_order(&state.goals, order, options);
            }
            // An order that is out is seen through, because only the answer tells what the machine does now.
            let (ended, visit) = {
                let mut visit = pin!(visit_machines(connect, &world, order.take(), options));
                tokio::select! {
                    biased;
                    ended = &mut step => (Some(ended), visit.await),
                    visit = &mut visit => (None, visit),
                }
            };
            if let Some((order, result)) = visit.order {
                match result {
                    Ok(found) => {
                        if let Some(outcome) = &mut outcome {
                            outcome.found(&order.goal_id, &found);
                        }
                        book_craft(state, slots, &order, &found, options);
                        failures.remove(&order.goal_id);
                    }
                    Err(error) => {
                        if let Some(sink) = &options.log {
                            let what = json!({"goal_id": order.goal_id, "error": format!("{error:#}")});
                            sink.write("decision", "craft_refused", what);
                        }
                        refused.insert(order.goal_id, Instant::now());
                    }
                }
                let _ = state.save();
            }
            look_at = Instant::now() + LOOK_AGAIN;
            if let Some(now) = visit.slots {
                (*slots, looked) = (now, true);
                book_jobs_gone(state, slots, options);
                (world.industry, world.now_ms) = (slots.clone(), now_ms());
                if wants_fuel && let Some(own) = find_slot(slots, FUEL_PRINTER) {
                    for slot in world.industry.values_mut().filter(|slot| slot.module_id == own.module_id) {
                        slot.state = IndustryJobState::Running;
                    }
                }
                let (mut orders, mut finished) = (Vec::new(), Vec::new());
                for (idx, goal) in state.goals.iter_mut().enumerate() {
                    let told = match &mut outcome {
                        Some(outcome) => outcome.tick(goal, &world),
                        None => goal.tick(&world),
                    };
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
                order = arbitrate(orders, &HashSet::new()).into_iter().next();
                if order.is_some() {
                    look_at = Instant::now();
                }
            }
            if let Some(ended) = ended {
                break ended;
            }
        };
        Flown { step: ended, looked, refused: refused.into_keys().collect(), done }
    }
}

/// Whether a goal is at a step that takes nothing but a machine.
pub(crate) fn needs_only_a_machine(goal: &ActiveGoal) -> bool {
    matches!(current_step(&goal.goal), Some(GoalKind::CraftOrder { .. } | GoalKind::FinishOrders))
}

/// Gives a machine its order, if there is one, and looks at all of them. Nothing comes of it without a connection.
async fn visit_machines<C: GhostClient>(
    connect: &impl AsyncFn() -> Result<C>,
    world: &ArbiterWorld,
    order: Option<CommandProposal>,
    options: &RunOptions,
) -> Visit {
    let mut visit = Visit::default();
    let Ok(mut client) = connect().await else { return visit };
    if let Some(order) = order {
        let result = Box::pin(execute_arbiter_command(&mut client, world, &order.command, 0.0, options)).await;
        visit.order = Some((order, result));
    }
    let machines = client.call("list_industry", json!({})).await;
    visit.slots = machines.ok().map(|machines| parse_industry_slots(&machines));
    visit
}
