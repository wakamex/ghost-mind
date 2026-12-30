//! What a step does about danger: it only stops the ship. The loop (`session.rs`) flies the escape and starts the step
//! again.

use crate::daemon::{park_requested, stop_requested, swap_request_full};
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

impl Interrupted {
    pub(crate) fn new(reason: String) -> Self {
        Self(reason)
    }
}

impl std::fmt::Display for Interrupted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Interrupted {}

/// Why the mission is to stop, as its pilot asks by the control file or by taking it off the stack.
pub(crate) fn stop_asked(options: &RunOptions) -> Option<String> {
    if let Some(ref ctrl) = options.control_file {
        if let Some(reason) = stop_requested(ctrl) {
            return Some(format!("daemon stop requested: {reason}"));
        }
        if let Some((reason, safe_only, _)) = swap_request_full(ctrl)
            && !safe_only
        {
            return Some(format!("daemon swap requested: {reason}"));
        }
        if let Some(reason) = park_requested(ctrl) {
            return Some(format!("daemon park requested: {reason}"));
        }
    }
    if !options.is_script_order
        && let (Some(stack_path), Some(goal_id)) = (&options.stack_file, &options.active_goal_id)
        && options.stack_cache.is_removed(stack_path, goal_id)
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
            let told = |limits| {
                stop_asked(&options)
                    .map(|reason| (true, reason))
                    .or_else(|| combat_signal(&options, &limits).map(|reason| (false, reason)))
            };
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

    #[test]
    fn safe_only_swap_request_does_not_cut_in_flight_mission_steps() {
        let dir = std::env::temp_dir().join(format!(
            "gmind_safe_only_swap_test_{}_{}",
            std::process::id(),
            crate::daemon::now_ms()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let ctrl = dir.join("daemon.control.json");
        let options = RunOptions {
            control_file: Some(ctrl.clone()),
            ..RunOptions::default()
        };

        // safe_only = true waits for the active mission to finish before swapping, so stop_asked
        // must NOT cut in-flight mission steps (otherwise mission and swap deadlock).
        crate::daemon::write_swap_request_full(&ctrl, "auto-update", true, true).unwrap();
        assert_eq!(stop_asked(&options), None);

        // Immediate (safe_only = false) swap still cuts in-flight steps cleanly.
        crate::daemon::write_swap_request_full(&ctrl, "manual swap", false, false).unwrap();
        let cut = stop_asked(&options).expect("immediate swap must cut step");
        assert!(cut.contains("daemon swap requested: manual swap"), "{cut}");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
