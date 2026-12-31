//! Fuel policy re-exports plus arbiter-aware trip fuel estimation.

pub use gmind_spec::fuel::*;
use crate::arbiter::{ActiveGoal, GoalKind};
use crate::step::Step;

/// Estimates the total D-Fuel (kg) required for `goal` to complete its remaining outbound casts,
/// return home, and keep `headroom.escape_reserve_kg`. Returns `0.0` for non-outbound goals
/// (such as `bingo-home`, fuel resupply missions, or craft/wait/go_home-only goals).
pub fn estimate_goal_trip_fuel_kg(
    goal: &ActiveGoal,
    policy: &FuelPolicy,
    headroom: &FuelHeadroom,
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
            Step::Route { .. } | Step::ScoutSystem { .. } => {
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
    let return_casts = if leaves_system {
        away.max(headroom.return_casts)
    } else {
        headroom.return_casts.max(in_home)
    };
    f64::from(outbound_casts.saturating_add(return_casts)) * headroom.per_cast_kg
        + headroom.escape_reserve_kg
}
