//! The ship's printers and refineries while a step has the ship.
//!
//! Missions that only craft share the stack with one that flies. A step can keep the daemon's loop for minutes, and a
//! job that is done meanwhile would wait that long to be collected, and the next one to be started. [`MachineWork`]
//! does both beside the step.

use crate::arbiter::{
    ActiveGoal, ArbiterState, ArbiterWorld, CommandProposal, FUEL_PRINTER, GoalFailure, GoalKind, GoalTick,
    IndustryJobState, IndustrySlot, arbitrate, book_craft, current_step, execute_arbiter_command, find_slot, log_order,
    parse_industry_slots,
};
use crate::daemon::{EventSignals, now_ms};
use crate::runner::RunOptions;
use anyhow::Result;
use gmind_client::GhostClient;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::future::{Future, pending, poll_fn};
use std::path::Path;
use std::pin::pin;
use std::sync::atomic::Ordering;
use std::task::Poll;
use std::time::Duration;
use tokio::time::{Instant, timeout};

/// The event that tells of a finished job.
const JOB_READY: &str = "industry_job_ready";
/// Time after which the machines are looked at without that event, and an order that was refused is tried again.
const LOOK_AGAIN: Duration = Duration::from_secs(30);

/// The goals and the machines while a step has the ship.
pub(crate) struct MachineWork<'a> {
    pub state: &'a mut ArbiterState,
    pub state_path: &'a Path,
    pub failures: &'a mut HashMap<String, GoalFailure>,
    pub slots: &'a mut HashMap<String, IndustrySlot>,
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
}

/// What came of an order, and what the machines do after it.
#[derive(Default)]
struct Visit {
    order: Option<(CommandProposal, Result<Value>)>,
    slots: Option<HashMap<String, IndustrySlot>>,
}

impl MachineWork<'_> {
    /// Sees `step` through, and meanwhile gives the machines their orders, one at a time and each on a connection that
    /// `connect` opens for it, because the step needs its own and the game closes one that is idle for 30 s. An order
    /// can hold up the whole game for most of a second, so none goes out while a Leap is under way, or once something
    /// has attacked the ship.
    pub async fn beside<T, C: GhostClient>(
        self,
        step: impl Future<Output = T>,
        connect: &impl AsyncFn() -> Result<C>,
    ) -> Flown<T> {
        let Self { state, state_path, failures, slots, world, wants_fuel, options, signals } = self;
        if !state.goals.iter().any(needs_only_a_machine) {
            return Flown { step: step.await, looked: false, refused: HashSet::new() };
        }
        let mut step = pin!(step);
        // The step looks out for other ships itself, and a job goes on wherever the ship goes.
        let mut world = ArbiterWorld { ship_is_busy: true, craft_held_reason: None, ..world.clone() };
        let mut refused: HashMap<String, Instant> = HashMap::new();
        let (mut looked, mut seen) = (false, 0);
        // Only what happens from now on counts.
        let _ = timeout(Duration::ZERO, signals.feed.next(&mut seen, &[])).await;
        let (mut order, mut wait) = (None, Duration::ZERO);
        let ended = loop {
            let due = async {
                let news = timeout(wait, signals.feed.next(&mut seen, &[JOB_READY])).await;
                if news.is_ok_and(|event| event["event"] != JOB_READY) {
                    pending::<()>().await;
                }
                // Only the step changes this, and whenever the step goes on, this is looked at again.
                let is_leaping = || signals.leaping.load(Ordering::Acquire);
                poll_fn(|_| if is_leaping() { Poll::Pending } else { Poll::Ready(()) }).await;
            };
            tokio::select! {
                biased;
                ended = &mut step => break ended,
                () = due => {}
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
                    Ok(_) => {
                        book_craft(state, slots, &order, options);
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
                let _ = state.save(state_path);
            }
            wait = LOOK_AGAIN;
            if let Some(now) = visit.slots {
                (*slots, looked) = (now, true);
                (world.industry, world.now_ms) = (slots.clone(), now_ms());
                if wants_fuel && let Some(own) = find_slot(slots, FUEL_PRINTER) {
                    for slot in world.industry.values_mut().filter(|slot| slot.module_id == own.module_id) {
                        slot.state = IndustryJobState::Running;
                    }
                }
                let mut orders = Vec::new();
                let ArbiterState { goals, delivered, .. } = &mut *state;
                for goal in goals {
                    let is_due = refused.get(&goal.id).is_none_or(|at| at.elapsed() >= LOOK_AGAIN);
                    if is_due && let GoalTick::Propose(wanted) = goal.tick(&world, delivered, options) {
                        orders.extend(wanted);
                    }
                }
                order = arbitrate(orders, &HashSet::new()).into_iter().next();
                if order.is_some() {
                    wait = Duration::ZERO;
                }
            }
            if let Some(ended) = ended {
                break ended;
            }
        };
        Flown { step: ended, looked, refused: refused.into_keys().collect() }
    }
}

/// Whether a goal is at a step that takes nothing but a machine.
fn needs_only_a_machine(goal: &ActiveGoal) -> bool {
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
