//! Fuel policy re-exports plus arbiter-aware trip fuel estimation.

pub use gmind_spec::fuel::*;
use crate::arbiter::{ActiveGoal, GoalKind};
use crate::step::{FlightTo, Step};
use ghost_world::Atlas;

/// Estimates the total D-Fuel (kg) required for `goal` to complete its remaining outbound casts,
/// return home, and keep `headroom.escape_reserve_kg` (or mission-level overrides when set).
/// Returns `0.0` for non-outbound goals (such as `bingo-home`, fuel resupply missions, or
/// craft/wait/go_home-only goals).
pub fn estimate_goal_trip_fuel_kg(
    goal: &ActiveGoal,
    policy: &FuelPolicy,
    headroom: &FuelHeadroom,
) -> f64 {
    estimate_goal_trip_fuel_kg_with_way_home(goal, policy, headroom, false)
}

/// Like [`estimate_goal_trip_fuel_kg`], honoring `way_home` (0 return casts unless the mission
/// explicitly sets `goal.return_casts`).
pub fn estimate_goal_trip_fuel_kg_with_way_home(
    goal: &ActiveGoal,
    policy: &FuelPolicy,
    headroom: &FuelHeadroom,
    way_home: bool,
) -> f64 {
    if is_fuel_management_goal(&goal.id) {
        return 0.0;
    }
    let mut outbound_casts = 0u32;
    let mut leaves_system = false;
    for step in goal.steps().iter().skip(goal.steps_done()) {
        let GoalKind::DelegatedStep { step, .. } = step else { continue };
        match step.as_ref() {
            Step::Cast { .. }
            | Step::LaidCast { .. }
            | Step::DuoCast { .. }
            | Step::StaticCast { .. }
            | Step::Backtrack { .. }
            | Step::WreckRound { .. } => {
                outbound_casts = outbound_casts.saturating_add(1);
            }
            Step::Jump { .. } => {
                outbound_casts = outbound_casts.saturating_add(1);
                leaves_system = true;
            }
            Step::ScoutSystem { .. } => {
                outbound_casts = outbound_casts.saturating_add(2);
                leaves_system = true;
            }
            _ => {}
        }
    }
    if outbound_casts == 0 {
        return 0.0;
    }
    let in_home = policy.effective_return_casts_in_home();
    let away = policy.return_casts_from_away.unwrap_or(DEFAULT_HOME_RETURN_CASTS_AWAY);
    let return_casts = goal.return_casts.unwrap_or_else(|| {
        if way_home {
            0
        } else if leaves_system {
            away.max(headroom.return_casts)
        } else {
            headroom.return_casts.max(in_home)
        }
    });
    let reserve_kg = goal
        .fuel_reserve_kg
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(headroom.escape_reserve_kg);
    f64::from(outbound_casts.saturating_add(return_casts)) * headroom.per_cast_kg + reserve_kg
}

/// Whether `steps` bring the ship home from `system_id` so that no fuel has to be kept for another
/// way back (matching [`is_way_home`]).
pub fn steps_are_way_home(steps: &[Step], system_id: u64, policy: &FuelPolicy, atlas: &Atlas) -> bool {
    let id_of = |name: &str| {
        let is_home = policy
            .home_system_name
            .as_deref()
            .is_some_and(|home| home.eq_ignore_ascii_case(name.trim()));
        policy
            .home_system_id
            .filter(|_| is_home)
            .or_else(|| atlas.system_id_by_name(name))
    };
    let home_id = policy
        .home_system_id
        .or_else(|| id_of(policy.home_system_name.as_deref()?));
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
    let remaining: Vec<Step> = goal
        .steps()
        .iter()
        .skip(goal.steps_done())
        .filter_map(|s| match s {
            GoalKind::DelegatedStep { step, .. } => Some((**step).clone()),
            _ => None,
        })
        .collect();
    steps_are_way_home(&remaining, system_id, policy, atlas)
}
