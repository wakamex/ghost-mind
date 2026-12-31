#[cfg(test)]
mod tests {
    use crate::runner::RunOptions;
    use crate::safety::{SafetyLimits, SafetySnapshot};
    use crate::step::{MissionStep, Step, parse_mission_str};
    use crate::duel::WhenAttacked;
    use ghost_world::shapes::{Vec3, add, dot, norm, normalize, scale, sub};
    use gmind_client::GhostClient;
    use serde_json::{Value, json};
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::time::Duration;
    use crate::exec::escape::*;
    use gmind_spec::daemon_core::EventSignals;
    use crate::exec::ExecContext;
    use crate::exec::leap_game::LeapGame;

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
            gmind_spec::daemon_core::now_ms()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let ctrl = dir.join("daemon.control.json");
        let options = RunOptions {
            control_file: Some(ctrl.clone()),
            ..RunOptions::default()
        };

        // safe_only = true waits for the active mission to finish before swapping, so stop_asked
        // must NOT cut in-flight mission steps (otherwise mission and swap deadlock).
        gmind_spec::daemon_core::write_swap_request_full(&ctrl, "auto-update", true, true).unwrap();
        assert_eq!(stop_asked(&options), None);

        // Immediate (safe_only = false) swap still cuts in-flight steps cleanly.
        gmind_spec::daemon_core::write_swap_request_full(&ctrl, "manual swap", false, false).unwrap();
        let cut = stop_asked(&options).expect("immediate swap must cut step");
        assert!(cut.contains("daemon swap requested: manual swap"), "{cut}");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
