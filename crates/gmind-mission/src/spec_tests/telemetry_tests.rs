#[cfg(test)]
mod tests {
    use ghost_world::safety_filter::{RiskEnvelope, SafetyCalibration, WorldState};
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
    use crate::telemetry::*;
    use crate::exec::leap_game::{LeapGame, READ_S};
    use crate::safety::read_safety_snapshot;
    use ghost_world::decision_replay::replay_log_files;
    use ghost_world::safety_filter::chain;

    #[tokio::test(start_paused = true)]
    async fn a_logged_client_reads_the_temperature_no_more_often_than_its_own() {
        let dir = tempfile::tempdir().unwrap();
        let sink = LogSink::spawn(dir.path().join("watch.ndjson"), "gmind-test").unwrap();
        let game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        let mut client = LoggingClient::new(game, sink);
        for _ in 0..3 {
            read_safety_snapshot(&mut client, &SafetyLimits::default()).await.unwrap();
        }
        assert_eq!(client.into_inner().calls["get_temperature"], 1);
    }

    #[tokio::test(start_paused = true)]
    async fn a_connection_beside_a_logged_one_goes_on_with_its_log() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("watch.ndjson");
        let sink = LogSink::spawn(&path, "gmind-test").unwrap();
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        let used = game.share(async |link| {
            let mut client = LoggingClient::new(link, sink.clone());
            client.log_change("outside", "cold", json!({}));
            let mut other = client.beside().await.unwrap();
            other.log_change("outside", "cold", json!({}));
            other.call("get_vitals", json!({})).await.unwrap();
        });
        used.await;
        sink.flush();
        let log = std::fs::read_to_string(&path).unwrap();
        let names = log.lines().map(|line| serde_json::from_str::<Value>(line).unwrap()["name"].clone());
        // The first is what every log begins with.
        assert_eq!(names.skip(1).collect::<Vec<_>>(), ["outside", "get_vitals"]);
    }

    #[tokio::test(start_paused = true)]
    async fn every_answer_in_the_log_tells_how_long_it_took() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("watch.ndjson");
        let sink = LogSink::spawn(&path, "gmind-test").unwrap();
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        game.order_s = 5.0;
        let mut client = LoggingClient::new(game, sink.clone());
        client.call("stop", json!({})).await.unwrap();
        let reads = [("get_vitals", json!({})), ("get_direction", json!({"ball_id": "nothing"}))];
        client.call_batch(&reads).await.unwrap();
        sink.flush();
        let log = std::fs::read_to_string(&path).unwrap();
        let records: Vec<Value> = log.lines().map(|line| serde_json::from_str(line).unwrap()).collect();
        let polls = records.iter().filter(|record| record["kind"] == "poll");
        let polls: Vec<_> =
            polls.map(|poll| (poll["name"].as_str().unwrap(), &poll["took_ms"], poll["error"].is_null())).collect();
        let read_ms = &json!((READ_S * 1e3) as u64);
        let order_ms = &json!(5_000);
        assert_eq!(polls, [("stop", order_ms, true), ("get_vitals", read_ms, true), ("get_direction", read_ms, false)]);
    }

    /// The decisions of this name that two minutes of looks around `game` leave in the log.
    async fn decisions(game: LeapGame, limits: &SafetyLimits, name: &str) -> Vec<Value> {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("watch.ndjson");
        let sink = LogSink::spawn(&path, "gmind-test").unwrap();
        let mut client = LoggingClient::new(game, sink.clone());
        for _ in 0..60 {
            read_safety_snapshot(&mut client, limits).await.unwrap();
            client.wait_event(&[], Duration::from_secs(2)).await.unwrap();
        }
        sink.flush();
        let log = std::fs::read_to_string(&path).unwrap();
        let records = log.lines().map(|line| serde_json::from_str::<Value>(line).unwrap());
        let named = records.filter(|r| r["name"] == name && r["kind"] == "decision");
        named.map(|r| r["payload"].clone()).collect()
    }

    #[tokio::test(start_paused = true)]
    async fn looks_in_a_step_log_a_verdict_on_the_players_around_when_it_changes() {
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        // It passes 5 km away and is too far off to come in time after 100 s.
        game.players = vec![("Passer", [500_000.0, 5_000.0, 15_000.0], [0.0, 0.0, -500.0])];
        let verdicts = decisions(game, &SafetyLimits::default(), "group_fire").await;
        assert_eq!(verdicts[0]["estimate"], json!(true));
        assert_eq!(verdicts[0]["could_fire"][0]["weapon_assumed"], json!(true));
        assert!(verdicts[0]["summary"].as_str().unwrap().contains("assumed Cutting Laser"));
        let verdicts: Vec<_> =
            verdicts.iter().map(|v| (v["verdict"].clone(), v["could_fire"][0]["name"].clone())).collect();
        assert_eq!(verdicts, [(json!("stay"), json!("Passer")), (json!("stay"), Value::Null)]);
    }

    #[tokio::test(start_paused = true)]
    async fn looks_log_which_friends_come_near_and_when_they_are_gone() {
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        game.tribe = Some(vec!["Mate"]);
        game.players = vec![("Mate", [500_000.0, 5_000.0, 0.0], [0.0, 400.0, 0.0])];
        let told = decisions(game, &SafetyLimits::default(), "group_fire").await;
        let told: Vec<_> = told.iter().map(|told| (told["verdict"].clone(), told["friends"].clone())).collect();
        assert_eq!(told, [(json!("stay"), json!(["Mate"])), (json!("stay"), json!([]))]);
    }

    #[tokio::test(start_paused = true)]
    async fn looks_log_a_verdict_on_the_raiders_around_where_they_count() {
        for flee_raiders in [true, false] {
            let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
            game.ship.hull_damage = 100.0;
            // At first nobody is near enough to do a point of damage.
            let coming = |y_m| ("Shambler", [500_000.0, y_m, 0.0], [0.0, -2_800.0, 0.0]);
            game.raiders = [vec![coming(300_000.0)], vec![coming(330_000.0); 11]].concat();
            let limits = SafetyLimits { flee_raiders, ..SafetyLimits::default() };
            let verdicts = decisions(game, &limits, "raid").await;
            assert!(verdicts.iter().all(|v| v["hull_left"] == 2_000.0), "{verdicts:?}");
            let told =
                |v: &Value| (v["raiders"].as_array().unwrap().len(), v["leap_first"] == true, v["verdict"].clone());
            let verdicts: Vec<_> = verdicts.iter().map(told).collect();
            let expected = [(1, false, "stay"), (12, false, "stay"), (12, true, "stay"), (12, true, "leave")]
                .map(|(raiders, leap_first, verdict)| (raiders, leap_first, json!(verdict)));
            assert_eq!(verdicts, if flee_raiders { &expected[..] } else { &[] });
        }
    }


    #[test]
    fn emitted_psf_snapshots_replay_with_zero_diffs() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("watch.ndjson");
        let cal = SafetyCalibration::default();
        let ws = WorldState {
            external_k: 90.0,
            internal_k: 130.0,
            overheat_at_k: 500.0,
            hull_hp: 2000.0,
            hull_max: 2000.0,
            cap_mj: 200.0,
            cap_max_mj: 250.0,
            ..WorldState::default()
        };
        let env = RiskEnvelope::default();
        let state = chain(&ws, &env, &cal);

        {
            let sink = LogSink::spawn(&path, "gmind-test").unwrap();
            sink.write_poll("get_temperature", &json!({}), &Ok(json!({"external": 90.0})), Duration::ZERO);
            sink.write_chain_snapshot("tick", Some(0), &ws, &env, &state);
        }

        // Wait briefly for the background writer thread to flush on drop.
        for _ in 0..100 {
            let text = std::fs::read_to_string(&path).unwrap_or_default();
            if text.lines().count() >= 3 {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }

        let summary = replay_log_files(&[path], None).unwrap();
        assert_eq!(summary.files_scanned, 1);
        assert_eq!(summary.calibrations_loaded, 1);
        assert_eq!(summary.total_snapshots, 1);
        assert_eq!(summary.exact, 1);
        assert_eq!(summary.loosening, 0);
        assert_eq!(summary.tightening, 0);
        assert_eq!(summary.parse_errors, 0);
    }
}
