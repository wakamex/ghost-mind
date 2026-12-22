//! Modular mission step executors backed by `gmind_client::GhostClient`, `ghost_world`, and
//! `crate::guard`.
//!
//! All executors share an explicit per-run `ExecContext` (no process-global statics), making them
//! re-entrant, parallel-testable with `MockClient`, and directly callable from both single-mission
//! runs and prioritized `stack` schedules.

pub mod beam;
pub mod combat;
pub mod creche;
#[cfg(test)]
pub(crate) mod creche_game;
pub mod dock;
pub(crate) mod fit;
pub mod harvest;
pub(crate) mod laid_cast;
pub mod leap;
#[cfg(test)]
pub(crate) mod leap_game;
pub mod nav;
pub(crate) mod pace;
pub(crate) mod route;
pub mod wreck;

use crate::runner::{
    LeaseKeeper, RunOptions, check_stop_or_combat_signal, handle_inflight_abort,
};
use crate::safety::{
    ObservedShipSample, SafetySnapshot, SafetyVerdict, StaggeredPollCache, evaluate_inflight,
    read_safety_snapshot,
};
use anyhow::{Result, bail};
use ghost_world::shapes::{Vec3, norm, sub};
use gmind_client::GhostClient;
use serde_json::json;
use std::collections::{HashMap, HashSet};

/// Per-run mutable state passed into modular step executors (replacing global statics).
pub struct ExecContext<'a> {
    pub baseline_hull_damage: f64,
    pub options: &'a RunOptions,
    pub(crate) lease: LeaseKeeper,
    pub poll_cache: StaggeredPollCache,
    /// Chronological `(solar_system_id, position)` breadcrumbs recorded during this run for `Backtrack`.
    pub track: Vec<(u64, Vec3)>,
    /// Container ball IDs already emptied or skipped as raider-guarded during this run.
    pub emptied_containers: HashSet<String>,
    /// Consecutive position/distance samples for `speed: null` nearby ships (build 3871971+),
    /// used to verify `parked_ok` without re-sleeping on every poll.
    pub observed_ship_samples: HashMap<String, ObservedShipSample>,
}

impl<'a> ExecContext<'a> {
    pub fn new(baseline_hull_damage: f64, options: &'a RunOptions) -> Self {
        Self {
            baseline_hull_damage,
            options,
            lease: LeaseKeeper::for_options(options),
            poll_cache: StaggeredPollCache::new(),
            track: Vec::new(),
            emptied_containers: HashSet::new(),
            observed_ship_samples: HashMap::new(),
        }
    }

    /// Looks after the ship while a step waits. Ends the step with an error when a stop was asked for,
    /// or when the ship is in danger, from which it gets away first. `doing` names the step in it.
    pub(crate) async fn look(
        &mut self,
        client: &mut impl GhostClient,
        doing: &str,
    ) -> Result<SafetySnapshot> {
        let options = self.options;
        let signal = check_stop_or_combat_signal(options);
        if let Some((true, reason)) = signal {
            let _ = client.call("stop", json!({})).await;
            bail!("{doing} stopped cleanly: {reason}");
        }
        self.lease.tick(client).await;
        let snap = read_safety_snapshot(client, &options.limits).await?;
        if let Some(position) = snap.position {
            self.record_position(snap.solar_system_id, position);
        }
        let mut reasons: Vec<String> = signal.into_iter().map(|(_, reason)| reason).collect();
        if let SafetyVerdict::Refuse(more) =
            evaluate_inflight(&snap, self.baseline_hull_damage, &options.limits)
        {
            reasons.extend(more);
        }
        if reasons.is_empty() {
            return Ok(snap);
        }
        let label = format!("aborted while {doing}");
        Err(handle_inflight_abort(client, &snap, &label, &reasons, options).await)
    }

    /// Appends a ship position sample when the ship moved at least 25 m from the previous breadcrumb
    /// in the same solar system.
    pub fn record_position(&mut self, system_id: u64, pos: Vec3) {
        if system_id == 0 {
            return;
        }
        let should_push = self
            .track
            .last()
            .is_none_or(|&(sid, prev)| sid != system_id || norm(sub(pos, prev)) >= 25.0);
        if should_push {
            self.track.push((system_id, pos));
            if self.track.len() > 2_000 {
                let excess = self.track.len() - 2_000;
                self.track.drain(0..excess);
            }
        }
    }
}
