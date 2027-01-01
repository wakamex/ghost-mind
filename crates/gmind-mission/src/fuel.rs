//! Fuel policy re-exports plus arbiter-aware trip fuel estimation.

pub use gmind_spec::fuel::*;
use crate::arbiter::{ActiveGoal, GoalKind};
use crate::step::{FlightTo, Step};
use ghost_world::Atlas;

/// The steps that `goal` has left and that fly the ship, the one under way first.
pub fn steps_left(goal: &ActiveGoal) -> Vec<Step> {
    let left = goal.steps().iter().skip(goal.steps_done());
    left.filter_map(|step| match step {
        GoalKind::DelegatedStep { step, .. } => Some((**step).clone()),
        _ => None,
    })
    .collect()
}

/// Estimates the total D-Fuel (kg) required for `goal`, whose steps left take the casts in `trip`, to
/// complete them, return home, and keep `headroom.escape_reserve_kg` (or mission-level overrides when set).
/// Returns `0.0` for non-outbound goals (such as `bingo-home`, fuel resupply missions, or
/// craft/wait/go_home-only goals).
pub fn estimate_goal_trip_fuel_kg(goal: &ActiveGoal, trip: &TripCasts<'_>, headroom: &FuelHeadroom) -> f64 {
    if is_fuel_management_goal(&goal.id) || !trip.is_outbound {
        return 0.0;
    }
    let casts = trip.casts.saturating_add(goal.return_casts.unwrap_or(trip.way_back));
    let reserve_kg = goal
        .fuel_reserve_kg
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(headroom.escape_reserve_kg);
    f64::from(casts) * headroom.per_cast_kg + reserve_kg
}

/// Whether `steps` bring the ship home from `system_id` so that no fuel has to be kept for another
/// way back (matching [`is_way_home`]).
pub fn steps_are_way_home(steps: &[Step], system_id: u64, policy: &FuelPolicy, atlas: &Atlas) -> bool {
    let id_of = |name: &str| policy.system_id_of(name, Some(atlas));
    let home_id = policy.home_id(Some(atlas));
    if home_id.is_none() || home_id == Some(system_id) {
        return false;
    }
    for step in steps {
        // The atlas has every system the ship has been in, so a name it does not have is not this one.
        let next_id = match step {
            Step::Jump { gate_to: Some(name), .. } | Step::LaidCast { system: Some(name), .. } => {
                id_of(name)
            }
            Step::Cast { target_id: Some(id), .. } => Some(*id),
            Step::Jump { .. }
            | Step::Flight(FlightTo::Home { .. })
            | Step::ScoutSystem { .. }
            | Step::Backtrack { .. } => return false,
            _ => continue,
        };
        if next_id == home_id {
            return true;
        }
        if next_id == Some(system_id) {
            return false;
        }
    }
    false
}

/// Whether the steps that `goal` has left bring the ship home from the system it is in, so that no fuel has to be
/// kept for another way back. They do when they name each system on the way and end in the home system. A mission that
/// has been in the home system, or comes back through this one first, is a round trip and keeps the reserve.
pub fn is_way_home(goal: &ActiveGoal, system_id: u64, policy: &FuelPolicy, atlas: &Atlas) -> bool {
    if goal.was_home {
        return false;
    }
    steps_are_way_home(&steps_left(goal), system_id, policy, atlas)
}
