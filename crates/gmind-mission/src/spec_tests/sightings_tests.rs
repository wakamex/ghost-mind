#[cfg(test)]
mod tests {
    use gmind_spec::daemon_core::now_ms;
    use crate::safety::NearbyShipSummary;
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
    use crate::sightings::*;
    use crate::exec::leap_game::LeapGame;
    use crate::safety::read_safety_snapshot;
    use gmind_client::MockClient;
    use std::io::Write;

    const SHIP: &str = "2100000001";
    const OURS: &str = "2100000002";

    /// Somebody who writes a file about the ships around.
    struct Observer(PathBuf);

    impl Observer {
        fn new(tag: &str) -> Self {
            let path = std::env::temp_dir().join(format!("gmind_sightings_{tag}_{}.ndjson", std::process::id()));
            let _ = std::fs::remove_file(&path);
            Self(path)
        }

        fn tells(&self, line: &str) {
            let file = std::fs::OpenOptions::new().create(true).append(true).open(&self.0);
            writeln!(file.unwrap(), "{line}").unwrap();
        }
    }

    impl Drop for Observer {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    /// What the ship is after a look, and whether it locks and whether it attacks ours.
    fn look(sightings: &Sightings, npc: bool, kind: &str) -> (String, bool, bool, bool) {
        let entry = json!({"ball_id": SHIP, "type_name": kind, "npc": npc, "targeting_me": false, "attacking_me": false});
        let mut ships = json!({"ships": [entry]});
        sightings.complete(&mut MockClient::new(), &json!({"ball_id": OURS}), &mut ships);
        let seen = &ships["ships"][0];
        let is = |what: &str| seen[what] == true;
        (seen["type_name"].as_str().unwrap().to_owned(), is("npc"), is("targeting_me"), is("attacking_me"))
    }

    #[tokio::test(start_paused = true)]
    async fn what_others_tell_completes_the_list_of_ships() {
        let (now, before) = (now_ms(), now_ms() - 20_000);
        let line = |at_ms: u64, rest: &str| format!(r#"{{"at_ms": {at_ms}, "ship": "{SHIP}", {rest}}}"#);
        let after = |at_ms: u64, whom: &str| line(at_ms, &format!(r#""type": null, "following": "{whom}""#));
        let shot = |at_ms: u64| line(at_ms, &format!(r#""shot_at_us": {{"fired_ms": {at_ms}, "arrives_ms": 0}}"#));
        let turns = line(now, r#""following": null, "facing": [0.0, 0.0, 0.0, 1.0], "throttle": 0.4"#);
        let hull = ("Hull", false, false, false);
        for (what, lines, listed, seen) in [
            ("a raider by its type", vec![line(now, r#""type": 92096"#)], (false, ""), ("Caird", true, false, false)),
            ("another type", vec![line(now, r#""type": 587"#)], (false, ""), ("", false, false, false)),
            ("told by the game", vec![line(now, r#""type": 99449"#)], (true, "Caird"), ("Caird", true, false, false)),
            ("comes after ours", vec![after(now, OURS)], (true, "Caird"), ("Caird", true, true, false)),
            ("comes after another", vec![after(now, SHIP)], (true, "Caird"), ("Caird", true, false, false)),
            ("a player comes after ours", vec![after(now, OURS)], (false, "Hull"), hull),
            ("did so long ago", vec![after(before, OURS)], (true, "Caird"), ("Caird", true, false, false)),
            ("then turns", vec![after(now, OURS), turns], (true, "Caird"), ("Caird", true, true, false)),
            ("then leaves", vec![after(now, OURS), after(now, SHIP)], (true, "Caird"), ("Caird", true, false, false)),
            ("shoots", vec![shot(now)], (true, "Caird"), ("Caird", true, false, true)),
            ("a player shoots", vec![shot(now)], (false, "Hull"), ("Hull", false, false, true)),
            ("shot long ago", vec![shot(before)], (true, "Caird"), ("Caird", true, false, false)),
            ("shoots again", vec![shot(now), shot(before)], (true, "Caird"), ("Caird", true, false, true)),
            ("half a line", vec![r#"{"at_ms""#.into(), after(now, OURS)], (true, "Caird"), ("Caird", true, true, false)),
        ] {
            let observer = Observer::new("lines");
            lines.iter().for_each(|line| observer.tells(line));
            let sightings = Sightings::of(std::slice::from_ref(&observer.0)).unwrap();
            let (kind, npc, locks, attacks) = seen;
            assert_eq!(look(&sightings, listed.0, listed.1), (kind.to_owned(), npc, locks, attacks), "{what}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn the_latest_line_of_all_observers_counts_and_a_missing_file_tells_nothing() {
        assert_eq!(Sightings::of(&[]), None);
        let [friend, tracker] = ["friend", "tracker"].map(Observer::new);
        let sightings = Sightings::of(&[friend.0.clone(), tracker.0.clone()]).unwrap();
        let locks = || look(&sightings, true, "Caird").2;
        let after = |ago_ms: u64, whom: &str| {
            format!(r#"{{"at_ms": {}, "ship": "{SHIP}", "following": "{whom}"}}"#, now_ms() - ago_ms)
        };
        assert!(!locks());
        friend.tells("no line of this kind");
        friend.tells(&after(1_000, OURS));
        assert!(locks(), "a file that comes later");
        tracker.tells(&after(2_000, SHIP));
        assert!(locks(), "an older line of another");
        tracker.tells(&after(500, SHIP));
        assert!(!locks(), "a newer line of another");
        // A file that is begun anew is shorter than it was.
        std::fs::remove_file(&friend.0).unwrap();
        friend.tells(&after(0, OURS));
        assert!(locks());
        tokio::time::advance(std::time::Duration::from_millis(COUNTS_MS + 1)).await;
        assert!(!locks(), "long ago by now");
    }

    #[tokio::test(start_paused = true)]
    async fn raiders_count_by_what_they_could_do_as_soon_as_they_come_after_the_ship() {
        let observer = Observer::new("raiders");
        let limits = SafetyLimits { sightings: Sightings::of(std::slice::from_ref(&observer.0)), ..SafetyLimits::default() };
        for (raiders, count) in [(1, false), (12, true)] {
            let mut game = LeapGame::new([600_000.0, 0.0, 0.0], [500_000.0, 0.0, 0.0], 0.0);
            game.raiders = vec![("Shambler", add(game.position, [0.0, 800.0, 0.0]), [0.0; 3]); raiders];
            for comes in [false, true] {
                if comes {
                    let line = json!({"at_ms": now_ms(), "ship": "Shambler", "following": "self-1"});
                    observer.tells(&line.to_string());
                }
                let snap = read_safety_snapshot(&mut game, &limits).await.unwrap();
                assert_eq!(!snap.aggressors.is_empty(), comes && count, "{raiders} raiders");
            }
            tokio::time::advance(std::time::Duration::from_millis(COUNTS_MS + 1)).await;
        }

        // One that the game does not name could be a player, until somebody tells what it is.
        let mut game = LeapGame::new([600_000.0, 0.0, 0.0], [500_000.0, 0.0, 0.0], 0.0);
        game.raiders = vec![("Shambler", add(game.position, [0.0, 60_000.0, 0.0]), [0.0; 3])];
        (game.attackers, game.untold) = (vec!["Shambler"], Some("Shambler"));
        for told in [false, true] {
            if told {
                observer.tells(r#"{"at_ms": 1, "ship": "Shambler", "type": 92100}"#);
            }
            let snap = read_safety_snapshot(&mut game, &limits).await.unwrap();
            assert_eq!(snap.aggressors.is_empty(), told);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn incoming_slugs_parse_trajectories_float_timestamps_and_expire_past_arrives_ms() {
        let observer = Observer::new("slugs");
        let sightings = Sightings::of(std::slice::from_ref(&observer.0)).unwrap();
        let t0 = now_ms() as f64;
        // 1. Standard sightings line with fractional ms timestamps and from/to endpoints (5 s flight -> 10 km/s along +X).
        observer.tells(&format!(
            r#"{{"at_ms": {t0}.4, "ship": "{SHIP}", "shot": {{"at": "{OURS}", "fired_ms": {t0}.4, "arrives_ms": {}.4, "from": [0.0, 0.0, 0.0], "to": [50000.0, 0.0, 0.0], "tolerance_m": 86.5}}, "shot_at_us": {{"fired_ms": {t0}.4, "arrives_ms": {}.4}}}}"#,
            t0 + 5_000.0,
            t0 + 5_000.0
        ));
        // 2. Explicit velocity line with start/velocity/tolerance_m.
        observer.tells(&format!(
            r#"{{"at_ms": {t0}, "ship": "2100000099", "shot": {{"fired_ms": {t0}, "arrives_ms": {}, "start": [0.0, 40000.0, 0.0], "velocity": [0.0, -8000.0, 0.0], "tolerance_m": 110.0}}}}"#,
            t0 + 4_000.0
        ));
        // 3. Own ship's shot (ours = true) and shot from self_ball_id must be ignored.
        observer.tells(&format!(
            r#"{{"at_ms": {t0}, "ship": "{OURS}", "ours": true, "shot": {{"fired_ms": {t0}, "arrives_ms": {}, "from": [0.0, 0.0, 0.0], "to": [10000.0, 0.0, 0.0]}}}}"#,
            t0 + 3_000.0
        ));

        // Query 1 s after launch with our ship at [50_000, 0, 0].
        let active = sightings.incoming_slugs([50_000.0, 0.0, 0.0], t0 + 1_000.4, Some(OURS));
        assert_eq!(active.len(), 2, "{active:?}");
        assert!((active[0].velocity[0] - 10_000.0).abs() < 1e-3, "{:?}", active[0]);
        assert!((active[0].to_slug[0] + 40_000.0).abs() < 1.0, "{:?}", active[0]);
        assert!((active[0].left_s - 4.0).abs() < 1e-3, "{:?}", active[0]);
        assert!((active[0].tolerance_m - 86.5).abs() < 1e-6, "{:?}", active[0]);
        assert!((active[1].velocity[1] + 8_000.0).abs() < 1e-3, "{:?}", active[1]);
        assert!((active[1].tolerance_m - 110.0).abs() < 1e-6, "{:?}", active[1]);

        // After 4.5 s only the 5 s slug remains; after 5.5 s both have expired.
        let mid = sightings.incoming_slugs([50_000.0, 0.0, 0.0], t0 + 4_500.0, Some(OURS));
        assert_eq!(mid.len(), 1);
        let expired = sightings.incoming_slugs([50_000.0, 0.0, 0.0], t0 + 5_600.0, Some(OURS));
        assert!(expired.is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn incoming_slugs_keep_multi_gun_salvos_handle_clock_skew_and_prune_slug_ended() {
        let observer = Observer::new("salvo_skew");
        let sightings = Sightings::of(std::slice::from_ref(&observer.0)).unwrap();
        let pc_t0 = now_ms() as f64;
        // Server clock is 2,000 ms behind PC clock.
        let srv_t0 = pc_t0 - 2_000.0;

        // Two guns fired in the exact same tick (different muzzle start / velocity) from the same shooter,
        // plus one exact duplicate from a second observer.
        observer.tells(&format!(
            r#"{{"at_ms": {pc_t0}, "ship": "{SHIP}", "shot": {{"fired_ms": {srv_t0}, "arrives_ms": {}, "from": [0.0, 0.0, 0.0], "to": [40000.0, 0.0, 0.0], "tolerance_m": 86.5}}}}"#,
            srv_t0 + 4_000.0
        ));
        observer.tells(&format!(
            r#"{{"at_ms": {pc_t0}, "ship": "{SHIP}", "shot": {{"fired_ms": {srv_t0}, "arrives_ms": {}, "from": [0.0, 20.0, 0.0], "to": [40000.0, 40.0, 0.0], "tolerance_m": 86.5}}}}"#,
            srv_t0 + 4_000.0
        ));
        observer.tells(&format!(
            r#"{{"at_ms": {pc_t0}, "ship": "{SHIP}", "shot": {{"fired_ms": {srv_t0}, "arrives_ms": {}, "from": [0.0, 0.0, 0.0], "to": [40000.0, 0.0, 0.0], "tolerance_m": 86.5}}}}"#,
            srv_t0 + 4_000.0
        ));

        // Flat effect-log line using ts_ms + sim_ms + module + name="slug_fired" (100 ms after server launch).
        observer.tells(&format!(
            r#"{{"ts_ms": {}, "sim_ms": {}, "name": "slug_fired", "ship": "{SHIP}", "ours": false, "module": "9001", "fired_ms": {srv_t0}, "arrives_ms": {}, "start": [0.0, 100.0, 0.0], "velocity": [10000.0, 0.0, 0.0], "tolerance_m": 86.5}}"#,
            pc_t0 + 100.0,
            srv_t0 + 100.0,
            srv_t0 + 4_000.0
        ));

        // 1 s later on PC clock: all 3 distinct slugs are active (duplicate dropped), with ~3 s left despite 2 s clock skew!
        let active = sightings.incoming_slugs([40_000.0, 0.0, 0.0], pc_t0 + 1_000.0, Some(OURS));
        assert_eq!(active.len(), 3, "multi-gun salvo + effect slug must all survive dedup: {active:?}");
        assert!((active[0].left_s - 3.0).abs() < 0.05, "skewed sightings line must keep 3 s left: {:?}", active[0]);
        assert!((active[2].left_s - 3.0).abs() < 0.05, "sim_ms-anchored effect line must keep 3 s left: {:?}", active[2]);

        // Emit slug_ended for module 9001 -> must prune module 9001 and keep the other two.
        observer.tells(&format!(
            r#"{{"ts_ms": {}, "sim_ms": {}, "name": "slug_ended", "ship": "{SHIP}", "ours": false, "module": "9001", "fired_ms": {srv_t0}, "arrives_ms": {}, "start": [0.0, 100.0, 0.0], "velocity": [10000.0, 0.0, 0.0]}}"#,
            pc_t0 + 1_100.0,
            srv_t0 + 1_100.0,
            srv_t0 + 4_000.0
        ));
        let after_end = sightings.incoming_slugs([40_000.0, 0.0, 0.0], pc_t0 + 1_200.0, Some(OURS));
        assert_eq!(after_end.len(), 2, "slug_ended must prune resolved slug and never re-add it: {after_end:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn drain_incoming_shots_emits_non_feral_close_shots_once_and_ignores_ferals_and_far_shots() {
        let observer = Observer::new("drain_shots");
        let sightings = Sightings::of(std::slice::from_ref(&observer.0)).unwrap();
        let t0 = now_ms();

        // 1. Player shot passing right by our ship at [36_000, 0, 0] (no shot_at_us required).
        observer.tells(&format!(
            r#"{{"at_ms": {t0}, "ship": "{SHIP}", "shot": {{"fired_ms": {t0}, "arrives_ms": {}, "from": [0.0, 0.0, 0.0], "to": [36000.0, 40.0, 0.0], "tolerance_m": 86.5}}}}"#,
            t0 + 4_500
        ));
        // 2. Duplicate line for the same shot -> must be deduplicated.
        observer.tells(&format!(
            r#"{{"at_ms": {t0}, "ship": "{SHIP}", "shot": {{"fired_ms": {t0}, "arrives_ms": {}, "from": [0.0, 0.0, 0.0], "to": [36000.0, 40.0, 0.0], "tolerance_m": 86.5}}}}"#,
            t0 + 4_500
        ));
        // 3. Feral (raider type 92100 = Shambler) shot at us -> must not flood incoming_shot.
        observer.tells(&format!(
            r#"{{"at_ms": {t0}, "ship": "2100000088", "type": 92100, "shot_at_us": {{"fired_ms": {t0}, "arrives_ms": {}}}}}"#,
            t0 + 2_000
        ));
        // 4. Far unrelated player shot missing us by 10 km -> ignored.
        observer.tells(&format!(
            r#"{{"at_ms": {t0}, "ship": "2100000077", "shot": {{"fired_ms": {t0}, "arrives_ms": {}, "from": [0.0, 10000.0, 0.0], "to": [36000.0, 10000.0, 0.0], "tolerance_m": 86.5}}}}"#,
            t0 + 4_500
        ));

        let player = NearbyShipSummary {
            ball_id: SHIP.into(),
            name: "Sniper".into(),
            distance_m: 36_000.0,
            ..Default::default()
        };
        let drained = sightings.drain_incoming_shots(Some([36_000.0, 0.0, 0.0]), Some(OURS), &[player], &[]);
        assert_eq!(drained.len(), 1, "{drained:?}");
        assert_eq!(drained[0].shooter_label, "Sniper");
        assert!((drained[0].miss_m.unwrap() - 40.0).abs() < 1.0);
        assert!(sightings.recent_shot_ms(SHIP).is_some());
        // Second drain is empty.
        assert!(sightings.drain_incoming_shots(Some([36_000.0, 0.0, 0.0]), Some(OURS), &[], &[]).is_empty());
    }
}
