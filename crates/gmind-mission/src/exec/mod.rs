//! Modular mission step executors backed by `gmind_client::GhostClient`, `ghost_world`, and
//! `crate::guard`.
//!
//! All executors share an explicit per-run `ExecContext` (no process-global statics), making them
//! re-entrant, parallel-testable with `MockClient`, and directly callable from both single-mission
//! runs and prioritized `stack` schedules.

pub mod combat;
pub mod dock;
pub mod harvest;
pub mod leap;
#[cfg(test)]
pub(crate) mod leap_game;
pub mod nav;
pub(crate) mod pace;
pub mod wreck;

use crate::runner::{LeaseKeeper, RunOptions};
use crate::safety::{ObservedShipSample, StaggeredPollCache};
use ghost_world::shapes::{Vec3, norm, sub};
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
