//! What a step does about danger: it only stops the ship. The loop (`session.rs`) flies the escape and starts the step
//! again.

use crate::daemon::{park_requested, stop_requested, swap_requested};
use crate::runner::RunOptions;
use gmind_client::GhostClient;
use serde_json::json;

/// The reasons to end a step that come from events instead of a look.
const UNDER_FIRE: &str = "Pipe 1 combat event (under active fire)";

const LOCKED: &str = "Pipe 1 event (locked by another ship)";

/// Why a step broke off in danger.
#[derive(Debug)]
pub(crate) struct Interrupted(String);

impl std::fmt::Display for Interrupted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Interrupted {}

/// Checks whether a manual `--stop`/`--park` control file or Pipe 1 combat event requires
/// immediate preemption during an active mission or stack run.
pub(crate) fn check_stop_or_combat_signal(options: &RunOptions) -> Option<(bool, String)> {
    if let Some(ref ctrl) = options.control_file {
        if let Some(reason) = stop_requested(ctrl) {
            return Some((true, format!("daemon stop requested: {reason}")));
        }
        if let Some(reason) = swap_requested(ctrl) {
            return Some((true, format!("daemon swap requested: {reason}")));
        }
        if let Some(reason) = park_requested(ctrl) {
            return Some((true, format!("daemon park requested: {reason}")));
        }
    }
    if let (Some(stack_path), Some(goal_id)) = (&options.stack_file, &options.active_goal_id)
        && stack_path.exists()
        && let Ok(sf) = crate::stack::load_stack_file(stack_path)
        && !sf.missions.iter().any(|m| m.id == *goal_id)
    {
        return Some((
            true,
            format!("mission \"{goal_id}\" removed from stack manifest"),
        ));
    }
    // The loop takes them up when it gets the ship away. Where the ship stands raiders, the next look tells whether such an
    // attack is a reason to leave.
    let signals = options.signals.as_ref().filter(|_| !options.limits.stands_raiders)?;
    let hit = signals.tells_of_hit();
    let why = if hit { UNDER_FIRE } else { LOCKED };
    (hit || signals.tells_of_lock()).then(|| (false, why.into()))
}

/// Stops the ship, and tells why the step breaks off.
pub(crate) async fn break_off(client: &mut impl GhostClient, label: &str, reasons: &[String]) -> anyhow::Error {
    let _ = client.call("stop", json!({})).await;
    Interrupted(format!("{label}: {}", reasons.join("; "))).into()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::daemon::EventSignals;
    use std::sync::Arc;

    #[test]
    fn a_step_ends_when_it_is_told_of_an_attack_but_leaves_that_to_whoever_gets_the_ship_away() {
        let hit = json!({"kind": "combat", "text": "26 from Frail Mycena - Penetrates"});
        for (event, payload, why) in [("locked_by", json!({}), LOCKED), ("game_message", hit, UNDER_FIRE)] {
            let signals = Arc::new(EventSignals::default());
            let mut options = RunOptions { signals: Some(Arc::clone(&signals)), ..RunOptions::default() };
            assert_eq!(check_stop_or_combat_signal(&options), None);
            signals.ingest(&json!({"event": event, "payload": payload}), None);
            for _ in 0..2 {
                assert_eq!(check_stop_or_combat_signal(&options), Some((false, why.to_owned())));
            }
            options.limits.stands_raiders = true;
            assert_eq!(check_stop_or_combat_signal(&options), None, "{event}: the next look tells");
        }
    }
}
