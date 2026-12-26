//! What a step does about danger: it only stops the ship. The loop (`session.rs`) flies the escape and starts the step
//! again.

use crate::daemon::{park_requested, stop_requested, swap_requested};
use crate::runner::RunOptions;
use crate::safety::SafetyLimits;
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
/// immediate preemption during an active mission, which goes by `limits`.
pub(crate) fn check_stop_or_combat_signal(options: &RunOptions, limits: &SafetyLimits) -> Option<(bool, String)> {
    let stop = stop_asked(options).map(|reason| (true, reason));
    stop.or_else(|| Some((false, combat_signal(options, limits)?)))
}

/// Why the mission is to stop, as its pilot asks by the control file or by taking it off the stack.
pub(crate) fn stop_asked(options: &RunOptions) -> Option<String> {
    if let Some(ref ctrl) = options.control_file {
        if let Some(reason) = stop_requested(ctrl) {
            return Some(format!("daemon stop requested: {reason}"));
        }
        if let Some(reason) = swap_requested(ctrl) {
            return Some(format!("daemon swap requested: {reason}"));
        }
        if let Some(reason) = park_requested(ctrl) {
            return Some(format!("daemon park requested: {reason}"));
        }
    }
    if let (Some(stack_path), Some(goal_id)) = (&options.stack_file, &options.active_goal_id)
        && stack_path.exists()
        && let Ok(sf) = crate::stack::load_stack_file(stack_path)
        && !sf.missions.iter().any(|m| m.id == *goal_id)
    {
        return Some(format!("mission \"{goal_id}\" removed from stack manifest"));
    }
    None
}

/// What the game has told of an attack on the ship, which is a reason to leave under `limits`. An attack by a ship that
/// the last look has found to be [no danger](crate::safety::SafetySnapshot::harmless) is none.
pub(crate) fn combat_signal(options: &RunOptions, limits: &SafetyLimits) -> Option<String> {
    // The loop takes them up when it gets the ship away. Where the ship stands raiders or spars, the next look tells
    // whether such an attack is a reason to leave.
    let looks_first = limits.stands_raiders || limits.spars_with.is_some();
    let signals = options.signals.as_ref().filter(|_| !looks_first)?;
    signals.forget_harmless_attackers();
    let hit = signals.tells_of_hit();
    let why = if hit { UNDER_FIRE } else { LOCKED };
    (hit || signals.tells_of_lock()).then(|| why.into())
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
    use crate::exec::ExecContext;
    use crate::exec::leap_game::LeapGame;
    use std::sync::Arc;

    #[test]
    fn a_step_ends_when_it_is_told_of_an_attack_but_leaves_that_to_whoever_gets_the_ship_away() {
        let hit = json!({"kind": "combat", "text": "26 from Frail Mycena - Penetrates"});
        for (event, payload, why) in [("locked_by", json!({}), LOCKED), ("game_message", hit, UNDER_FIRE)] {
            let signals = Arc::new(EventSignals::default());
            let options = RunOptions { signals: Some(Arc::clone(&signals)), ..RunOptions::default() };
            let told = |limits| check_stop_or_combat_signal(&options, &limits);
            assert_eq!(told(SafetyLimits::default()), None);
            signals.ingest(&json!({"event": event, "payload": payload}), None);
            for _ in 0..2 {
                assert_eq!(told(SafetyLimits::default()), Some((false, why.to_owned())));
            }
            for limits in [
                SafetyLimits { stands_raiders: true, ..SafetyLimits::default() },
                SafetyLimits { spars_with: Some("p-1".into()), ..SafetyLimits::default() },
            ] {
                assert_eq!(told(limits), None, "{event}: the next look tells");
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_step_that_takes_up_a_spar_goes_on_under_its_partners_fire() {
        for partner in [Some("Partner"), None] {
            let mut game = LeapGame::new([172.0e9, 0.0, 0.0], [0.0; 3], 0.0);
            game.players = vec![("Partner", [172.0e9, 9_000.0, 0.0], [0.0; 3])];
            let options = RunOptions { signals: Some(Arc::clone(&game.signals)), ..RunOptions::default() };
            let mut ctx = ExecContext::new(0.0, &options);
            ctx.limits.spars_with = partner.map(str::to_owned);
            ctx.look(&mut game, "weaving").await.unwrap();
            (game.ship.hull_damage, game.attackers) = (90.0, vec!["Partner"]);
            game.tell_of_hit("90 from Partner [TAG] - Railgun - Hits");
            assert_eq!(ctx.look(&mut game, "weaving").await.is_ok(), partner.is_some());
        }
    }
}
