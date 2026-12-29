//! Orders that go on beside the daemon's loop.
//!
//! The game takes seconds, and with many hundred stacks in the hold up to half a minute, to answer an order that changes
//! the hold. What it is asked on another connection it answers meanwhile. So such an order gets a connection of its own,
//! and the loop goes on looking at the ship and can get it away.
//!
//! The game's client may pass on an order to fly only after that answer. So an order that takes long waits while the ship
//! may have to leave before it is answered.

use crate::arbiter::{ArbiterWorld, CommandProposal, ResourceSlot, ShipCommand, execute_arbiter_command};
use crate::daemon::{EventSignals, now_ms};
use crate::group_fire::{Arms, Exposure};
use crate::runner::RunOptions;
use crate::safety::SafetySnapshot;
use crate::step::Step;
use anyhow::Result;
use gmind_client::GhostClient;
use serde_json::Value;
use std::cell::RefCell;
use std::future::{Future, poll_fn};
use std::pin::{Pin, pin};
use std::rc::Rc;
use std::task::Poll;
use std::time::Duration;
use tokio::time::Instant;

/// An order that has been given, and what it goes by.
pub(crate) struct Order {
    pub action: Option<crate::telemetry::Action>,
    pub win: CommandProposal,
    pub options: RunOptions,
    /// How far its goal had come before.
    pub before: Value,
    pub started_ms: u64,
}

impl Order {
    pub fn new(win: CommandProposal, options: RunOptions, action: Option<crate::telemetry::Action>) -> Self {
        Self { action, before: options.progress.value(), win, options, started_ms: now_ms() }
    }
}

/// An order that has a connection of its own.
pub(crate) struct UnderWay {
    pub order: Order,
    /// What the loop saw before it.
    pub world: Rc<ArbiterWorld>,
    since: Instant,
    goes_on: Pin<Box<dyn Future<Output = Result<Value>>>>,
    answer: Option<Result<Value>>,
}

impl UnderWay {
    /// Gives `order` on `client`, which nothing else uses.
    pub fn new(order: Order, world: &ArbiterWorld, base_hull: f64, mut client: impl GhostClient + 'static) -> Self {
        let world = Rc::new(world.clone());
        let (command, options, seen) = (order.win.command.clone(), order.options.clone(), Rc::clone(&world));
        let goes_on = async move { execute_arbiter_command(&mut client, &seen, &command, base_hull, &options).await };
        let goes_on = crate::telemetry::Action::scope(order.action.clone(), goes_on);
        Self { order, world, since: Instant::now(), goes_on: Box::pin(goes_on), answer: None }
    }

    pub fn is_answered(&self) -> bool {
        self.answer.is_some()
    }

    /// Waits for the answer.
    pub async fn answer(&mut self) -> Result<Value> {
        match self.answer.take() {
            Some(answer) => answer,
            None => self.goes_on.as_mut().await,
        }
    }
}

/// Sees the loop through, and what it has given beside itself. An answer that takes longer than a tick ends the loop's
/// wait, so that the next order need not wait for the end of it.
pub(crate) async fn drive<T>(
    this: impl Future<Output = T>,
    under_way: &RefCell<Option<UnderWay>>,
    signals: &EventSignals,
    tick: Duration,
) -> T {
    let mut this = pin!(this);
    poll_fn(|cx| {
        // The loop goes first, because it may give an order or drop one.
        let ended = this.as_mut().poll(cx);
        if let Some(out) = under_way.borrow_mut().as_mut().filter(|out| !out.is_answered())
            && let Poll::Ready(answer) = out.goes_on.as_mut().poll(cx)
        {
            out.answer = Some(answer);
            if out.since.elapsed() >= tick {
                signals.end_wait();
            }
        }
        ended
    })
    .await
}

/// Whether the game takes long to answer an order, because it changes the hold.
pub(crate) fn takes_long(order: &CommandProposal) -> bool {
    refuels(order) || is_for_machine(order)
}

/// How many seconds the game usually takes to answer an order that [takes long](takes_long), with so many stacks in the
/// hold. Half of 424 collects, 425 starts of a job and 589 refuellings took longer.
pub(crate) fn usual_s(order: &CommandProposal, stacks: usize) -> f64 {
    match order.command {
        ShipCommand::CollectCraft { .. } => 1.1 + 0.007 * stacks as f64,
        ShipCommand::StartCraft { .. } => 1.1,
        _ => 3.2,
    }
}

/// Why a ship among other players cannot spare the `busy_s` in which it could not leave: if they attacked now, they might
/// kill it before it got away.
pub(crate) fn danger_meanwhile(snap: &SafetySnapshot, arms: &Arms, busy_s: f64) -> Option<String> {
    danger_meanwhile_for(&snap.all_players, snap, arms, busy_s)
}

pub(crate) fn danger_meanwhile_for(
    players: &[crate::safety::NearbyShipSummary],
    snap: &SafetySnapshot,
    arms: &Arms,
    busy_s: f64,
) -> Option<String> {
    let now = snap.danger.as_ref()?;
    let danger = Exposure::with_dodge(players, arms, now.hull_left, now.leap_out_mps, busy_s, snap.dodge_profile());
    danger.must_leave().then(|| format!("the ship could not leave for {busy_s:.1} s, and {}", danger.reason()))
}

pub(crate) fn refuels(order: &CommandProposal) -> bool {
    matches!(&order.command, ShipCommand::ExecuteStep { step, .. } if matches!(**step, Step::Refuel { .. }))
}

pub(crate) fn is_for_machine(order: &CommandProposal) -> bool {
    matches!(order.resource, ResourceSlot::Printer { .. })
}
