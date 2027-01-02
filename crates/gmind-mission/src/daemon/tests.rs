use super::*;
use crate::exec::leap_game::LeapGame;
use crate::group_fire::Exposure;
use gmind_client::MockClient;
use serde_json::Value;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "gmind_daemon_{tag}_{}_{}",
        std::process::id(),
        now_ms()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn reconnect_backoff_escalates_and_resets_after_healthy_uptime() {
    let mut st = ReconnectState::default();
    assert_eq!(st.record_disconnect(Duration::from_secs(1)), Duration::from_secs(1));
    assert_eq!(st.record_disconnect(Duration::from_secs(1)), Duration::from_secs(2));
    assert_eq!(st.record_disconnect(Duration::from_secs(1)), Duration::from_secs(5));
    assert_eq!(st.record_disconnect(Duration::from_secs(1)), Duration::from_secs(5));
    assert_eq!(st.record_disconnect(Duration::from_secs(20)), Duration::from_secs(1));
    assert_eq!(st.consecutive_failures, 0);
}

#[tokio::test]
async fn events_end_the_waits_for_them_and_combat_ends_every_wait() {
    let signals = EventSignals::new();
    let mut seen = 0;
    let hit = json!({"kind": "combat", "text": "112 hits from HostileLaser"});
    for (event, payload, combat, change) in [
        ("object_added", json!({}), false, true),
        ("scan_finished", json!({}), false, true),
        ("cast_arrived", json!({}), false, true),
        ("status_effect_disarmed", json!({}), false, true),
        ("came_to_rest", json!({}), false, false),
        ("game_message", json!({"kind": "info", "text": "hello"}), false, false),
        ("game_message", hit, true, false),
        ("attacked_by", json!({}), true, false),
        ("locked_by", json!({}), true, false),
        ("hull_low", json!({}), true, false),
        ("hull_critical", json!({}), true, false),
    ] {
        let changes = signals.changes.load(Ordering::Acquire);
        signals.ingest(&json!({"params": {"event": event, "payload": payload}}), None);
        let now = Duration::ZERO;
        let (mut unseen, name) = (seen, [event]);
        let named = tokio::time::timeout(now, signals.feed.next(&mut unseen, &name)).await;
        assert_eq!(named.unwrap(), json!({"event": event, "payload": payload}));
        let other = tokio::time::timeout(now, signals.feed.next(&mut seen, &["jumped"])).await;
        assert_eq!(other.is_ok(), combat, "{event}");
        let changes = signals.changes.load(Ordering::Acquire) - changes;
        assert_eq!(changes, u64::from(change), "{event}");
    }
}

#[test]
fn a_jump_goes_through_a_gate_unless_it_ends_a_cast() {
    let signals = EventSignals::new();
    let tell = |event: &str, payload: Value| {
        signals.ingest(&json!({"event": event, "payload": payload}), None);
    };
    let cast = |to: u64| tell("cast_arrived", json!({"outcome": "arrived", "solar_system_id": to}));
    let jump = |from: u64, to: u64| {
        tell("jumped", json!({"from_solar_system_id": from, "to_solar_system_id": to}));
    };
    cast(1);
    for (from, to) in [(1, 2), (2, 3), (3, 2), (2, 1)] {
        jump(from, to);
    }
    assert_eq!(signals.take_cast_arrived(), Some(1));
    cast(4);
    jump(1, 4);
    jump(4, 5);
    assert_eq!([signals.take_cast_arrived(), signals.take_cast_arrived()], [Some(4), None]);
    let gates: Vec<_> = signals.take_gate_jumps().iter().map(|jump| (jump.from, jump.to)).collect();
    assert_eq!(gates, [(1, 2), (2, 3), (3, 2), (2, 1), (4, 5)]);
    assert_eq!(signals.take_gate_jumps(), []);
}

#[test]
fn the_record_of_a_cast_names_the_system_it_came_down_in() {
    let now = (1, Some([3e8, 0.0, 0.0]));
    for (landed_in, to, distance_m) in [(2, 2, json!(null)), (1, 1, json!(3e8)), (0, 1, json!(3e8))] {
        let record = passive_cast((Some(1), Some([0.0; 3])), landed_in, now);
        assert_eq!((&record["dest_system_id"], &record["distance_m"]), (&json!(to), &distance_m));
    }
}

#[tokio::test(start_paused = true)]
async fn attacks_are_forgotten_only_when_nobody_else_has_attacked_since_the_last_cast() {
    let far = || ["far-1", "far-2"].map(str::to_owned).into();
    type Told = &'static [(&'static str, &'static str)];
    let cases: [(Told, [bool; 2]); 7] = [
        (&[("attacked_by", "far-1"), ("attacked_by", "far-2"), ("locked_by", "far-1")], [false, false]),
        (&[("attacked_by", "far-1"), ("attacked_by", "near")], [true, false]),
        (&[("attacked_by", "far-1"), ("locked_by", "near"), ("locked_by", "far-1")], [false, true]),
        (&[("attacked_by", "near"), ("cast_arrived", "arrived"), ("attacked_by", "far-1")], [false, false]),
        (&[("attacked_by", "near"), ("cast_arrived", "broke"), ("attacked_by", "far-1")], [false, false]),
        (&[("attacked_by", "near"), ("cast_arrived", "broke")], [true, false]),
        (&[("attacked_by", "")], [true, false]),
    ];
    for (events, counts) in cases {
        let signals = EventSignals::new();
        for (event, who) in events {
            let payload = match *event {
                "cast_arrived" => json!({"outcome": who}),
                _ => json!({"ball_id": (!who.is_empty()).then_some(who)}),
            };
            signals.ingest(&json!({"event": event, "payload": payload}), None);
            tokio::time::advance(Duration::from_secs(1)).await;
        }
        signals.feed.set_harmless(far());
        signals.forget_harmless_attackers();
        assert_eq!([signals.take_under_fire(), signals.take_locked()], counts, "{events:?}");
    }
    let signals = EventSignals::new();
    signals.ingest(&json!({"event": "attacked_by", "payload": {"ball_id": "far-1"}}), None);
    signals.ingest(&json!({"event": "hull_low", "payload": {}}), None);
    signals.feed.set_harmless(far());
    signals.forget_harmless_attackers();
    assert!(signals.take_under_fire(), "the hull tells of a hit");
}

#[tokio::test(start_paused = true)]
async fn an_attack_from_out_of_reach_neither_counts_nor_ends_a_wait_until_the_ship_has_landed_elsewhere() {
    let signals = EventSignals::new();
    let mut seen = 0;
    let mut counts = async |event: &str, who: &str| {
        signals.ingest(&json!({"event": event, "payload": {"ball_id": who, "outcome": "arrived"}}), None);
        let ends_a_wait = tokio::time::timeout(Duration::ZERO, signals.feed.next(&mut seen, &[])).await.is_ok();
        (signals.take_under_fire() || signals.take_locked(), ends_a_wait)
    };
    signals.feed.set_harmless(["far".to_owned()].into());
    for event in ["attacked_by", "locked_by"] {
        assert_eq!(counts(event, "far").await, (false, false), "{event}");
        assert_eq!(counts(event, "near").await, (true, true), "{event}");
    }
    assert_eq!(counts("cast_arrived", "").await, (false, false));
    for event in ["attacked_by", "locked_by"] {
        assert_eq!(counts(event, "far").await, (true, true), "{event} at another place");
    }
}

#[test]
fn a_cast_that_arrives_leaves_older_hits_and_locks_behind() {
    let signals = EventSignals::new();
    let tell = |event: &str, payload: Value| {
        signals.ingest(&json!({"event": event, "payload": payload}), None);
    };
    let hit = json!({"kind": "combat", "text": "30 from Frail Mycena - Penetrates"});
    for (outcome, left_behind) in
        [("arrived", true), ("off_target", true), ("broke", false), ("locus", false)]
    {
        for (event, payload) in [
            ("game_message", hit.clone()),
            ("attacked_by", json!({})),
            ("hull_low", json!({})),
            ("locked_by", json!({})),
        ] {
            tell(event, payload.clone());
            tell("cast_arrived", json!({"outcome": outcome}));
            let left = (signals.take_got_away(), signals.take_under_fire() || signals.take_locked());
            assert_eq!(left, (left_behind, !left_behind), "{event}, then {outcome}");

            tell("cast_arrived", json!({"outcome": outcome}));
            tell(event, payload);
            assert!(signals.take_under_fire() || signals.take_locked(), "{outcome}, then {event}");
            signals.take_got_away();
        }
    }
}

#[test]
fn a_hit_happened_when_the_game_says_not_when_it_arrives() {
    let dir = temp_dir("game_time");
    let log_path = dir.join("watch.ndjson");
    let sink = LogSink::spawn(&log_path, "gmind-daemon").unwrap();
    let signals = EventSignals::new();
    let hit = json!({"kind": "combat", "text": "41 from Raider Alpha - Cutting Laser - Hits"});
    let arrives_ms = now_ms();
    for params in [
        json!({"event": "game_message", "time": 1_000.5, "payload": hit}),
        json!({"event": "game_message", "payload": hit}),
    ] {
        signals.ingest(&json!({"method": "event", "params": params}), Some(&sink));
    }
    let at_ms: Vec<u64> = signals.drain_combat_messages().iter().map(|hit| hit.0).collect();
    assert!(at_ms[0] == 1_000_500 && at_ms[1] >= arrives_ms, "{at_ms:?}");
    sink.flush();
    let log = std::fs::read_to_string(&log_path).unwrap();
    let records = log.lines().map(|line| serde_json::from_str::<Value>(line).unwrap());
    let events: Vec<Value> = records.filter(|record| record["kind"] == "event").collect();
    assert_eq!((&events[0]["game_time"], &events[0]["payload"]), (&json!(1_000.5), &hit));
    assert!(events[1].get("game_time").is_none(), "{}", events[1]);
    drop(sink);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn shadow_session_emits_watch_ndjson_v1_events_polls_and_zero_diff_psf_snapshots() {
    let dir = temp_dir("shadow");
    let log_path = dir.join("watch.ndjson");
    let sink = LogSink::spawn(&log_path, "gmind-shadow").unwrap();
    let signals = EventSignals::new();

    // Simulate Pipe 1 receiving a manual Cutting Laser combat hit + object_added event.
    signals.ingest(
        &json!({"event": "object_added", "payload": {"ball_id": "rock-2"}}),
        Some(&sink),
    );
    signals.ingest(
        &json!({"event": "game_message", "payload": {"kind": "combat", "text": "112 hits from HostileLaser"}}),
        Some(&sink),
    );
    assert!(signals.incoming_combat_hit.load(Ordering::Acquire));

    let mut raw = MockClient::new();
    raw.set_holds_lease(false);
    raw.set_strict_lease_check(true); // Proves shadow mode NEVER calls any mutating command!
    raw.set_default(
        "get_ship_state",
        json!({"in_space": true, "ball_id": "self-1", "solar_system_id": 1, "position": [10_000.0, 0.0, 0.0], "speed": 0.0}),
    );
    raw.set_default(
        "get_temperature",
        json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
    );
    raw.set_default("get_shell_status", json!({"shell_points": 2.0, "shell_points_cap": 100.0}));
    raw.set_default(
        "get_vitals",
        json!({"hull_hp": 2000.0, "hull_damage": 0.0, "capacitor": 240.0, "capacitor_capacity": 250.0, "fuel": 400.0}),
    );
    // Tick 1: unprofiled nearby pilot parked at 18 km (outside 15 km FCU range -> watch).
    // Tick 2: same pilot accelerates and closes to 12 km at 900 m/s (evade escalation!).
    raw.push_reply(
        "list_ships",
        json!({"ships": [{"ball_id": "p-unk", "npc": false, "pilot_name": "ScoutAnon", "distance": 18_000.0, "speed": 0.0}]}),
    );
    raw.set_default(
        "list_ships",
        json!({"ships": [{"ball_id": "p-unk", "npc": false, "pilot_name": "ScoutAnon", "distance": 12_000.0, "speed": 900.0}]}),
    );
    raw.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
    raw.set_default("get_flight_input", json!({"guided": {"flight": null}}));
    raw.set_default("get_cast_status", json!({"plotted": false}));
    raw.set_default("list_abilities", json!({"ship_powered": true, "abilities": []}));
    raw.set_default("list_overview", json!({"objects": []}));
    raw.set_default(
        "list_nearby",
        json!({"objects": [{"ball_id": "ast-1", "category_name": "Asteroid", "type_name": "Silicate", "distance": 1_500.0}]}),
    );
    raw.push_reply(
        "get_direction",
        json!({"direction": [0.0, 1.0, 0.0], "centre_distance": 12_030.0, "distance": 12_000.0}),
    );
    raw.push_reply(
        "get_direction",
        json!({"direction": [1.0, 0.0, 0.0], "centre_distance": 1_700.0, "distance": 1_500.0}),
    );
    raw.set_default(
        "get_direction",
        json!({"direction": [0.0, 1.0, 0.0], "centre_distance": 12_030.0, "distance": 12_000.0}),
    );
    raw.set_default("get_collision_shapes", json!({"shapes": []}));
    raw.set_default("list_cargo", json!({"items": []}));
    raw.set_default("list_modules", json!({"modules": []}));
    raw.set_default("list_landmarks", json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}));

    let mut logged = crate::telemetry::LoggingClient::new(raw, sink.clone());
    let cfg = ShadowConfig {
        atlas_path: None,
        overlay_path: None,
        tick_interval: Duration::ZERO,
        max_ticks: 3,
        max_duration: None,
        control_file: None,
        character_id: Some(12345),
        character_name: Some("TestPilot".into()),
        subscribed_events: vec!["game_message".into(), "object_added".into()],
    };
    let rep = run_shadow_session(
        &mut logged,
        &sink,
        signals,
        &cfg,
        &LocalOverlay::default(),
    )
    .await
    .unwrap();
    assert_eq!(rep.ticks, 3);
    assert_eq!(rep.events_received, 2);
    assert!(rep.psf_snapshots_emitted >= 1);
    assert_eq!(rep.contacts_seen, 2, "must emit watch on first sighting + evade on escalation");

    // Verify static occluder collision shapes were queried ONCE across 3 ticks.
    let inner = logged.into_inner();
    let shape_calls = inner
        .history()
        .iter()
        .filter(|c| c.command == "get_collision_shapes")
        .count();
    assert_eq!(shape_calls, 1, "get_collision_shapes must be cached per static rock");
    sink.flush();
    drop(sink);

    let body = std::fs::read_to_string(&log_path).unwrap();
    assert!(body.contains("\"kind\":\"meta\",\"name\":\"start\""), "{body}");
    assert!(body.contains("\"character_id\":12345"), "{body}");
    assert!(body.contains("\"events\":[\"game_message\",\"object_added\"]"), "{body}");
    assert!(body.contains("\"name\":\"get_flight_input\""), "{body}");
    assert!(body.contains("\"kind\":\"event\",\"name\":\"game_message\""), "{body}");
    assert!(body.contains("\"action_taken\":\"watch\""), "{body}");
    assert!(body.contains("\"action_taken\":\"evade\""), "{body}");
    assert!(body.contains("\"reaction\":\"close_company\""), "{body}");
    assert!(body.contains("\"reaction\":\"evade_course\""), "{body}");
    assert!(body.contains("\"kind\":\"unknown\""), "{body}");
    assert!(body.contains("\"closing_mps\":"), "{body}");
    // Verify resolved player 3D position [10000, 12030, 0] appears in psf_snapshot (NOT own [10000, 0, 0]).
    assert!(body.contains("12030.0"), "player pos must reflect get_direction offset: {body}");
    let replay = ghost_world::decision_replay::replay_log_files(&[log_path], None).unwrap();
    assert!(replay.total_snapshots >= 1);
    assert_eq!(replay.exact, replay.total_snapshots);
    assert_eq!(replay.loosening, 0);
    assert_eq!(replay.tightening, 0);

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn the_damage_of_a_ship_just_boarded_is_no_hit_and_the_other_ship_was_not_repaired() {
    let dir = temp_dir("two_ships");
    let log_path = dir.join("watch.ndjson");
    let sink = crate::telemetry::LogSink::spawn(&log_path, "gmind-shadow").unwrap();
    let cfg = ShadowConfig {
        atlas_path: None,
        overlay_path: None,
        tick_interval: Duration::from_secs(1),
        max_ticks: 12,
        max_duration: None,
        control_file: None,
        character_id: None,
        character_name: None,
        subscribed_events: Vec::new(),
    };
    let overlay = LocalOverlay::default();
    let mut game = LeapGame::with_two_ships().await;
    game.boards_s = vec![3.5, 7.5];
    run_shadow_session(&mut game, &sink, EventSignals::new(), &cfg, &overlay).await.unwrap();
    assert_eq!((game.ship.item_id, game.boards_s.len()), (1, 0));
    sink.flush();
    let log = std::fs::read_to_string(&log_path).unwrap();
    assert!(log.contains("psf_snapshot") && !log.contains(r#""contact":"Hit""#), "{log}");
    assert!(!log.contains(r#""name":"repair""#), "{log}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn lease_heartbeat_tracks_liveness_and_reclaim_fencing() {
    let hb = LeaseHeartbeat::new();
    assert!(hb.is_alive(LEASE_HEARTBEAT_MAX_AGE));
    assert!(!hb.take_reclaimed());
    hb.mark_reclaimed();
    assert!(hb.take_reclaimed());
    assert!(!hb.take_reclaimed());
    // Simulate stale owner loop heartbeat -> dead-man switch refuses renewal.
    tokio::time::advance(Duration::from_secs(30)).await;
    assert!(!hb.is_alive(LEASE_HEARTBEAT_MAX_AGE));
    hb.beat();
    assert!(hb.is_alive(LEASE_HEARTBEAT_MAX_AGE));
}

#[test]
fn park_control_client_exit_window_and_daemon_health_behave_as_specified() {
    let dir = temp_dir("deadman_park");
    let ctrl = dir.join("daemon.control.json");
    let status_file = dir.join("daemon.status.json");
    let log_file = dir.join("watch.ndjson");

    write_park_request(&ctrl, "operator emergency").unwrap();
    assert_eq!(park_requested(&ctrl).as_deref(), Some("operator emergency"));
    assert!(stop_requested(&ctrl).is_none());
    assert!(swap_requested(&ctrl).is_none());
    clear_control_file(&ctrl);
    assert!(park_requested(&ctrl).is_none());

    // Client-exit trigger fires once pipe loss crosses window and honors cooldown.
    let mut r = ReconnectState::default();
    assert!(!r.should_trigger_client_exit(1_000, Duration::from_secs(15), Duration::from_secs(120)));
    assert!(!r.should_trigger_client_exit(15_999, Duration::from_secs(15), Duration::from_secs(120)));
    assert!(r.should_trigger_client_exit(16_000, Duration::from_secs(15), Duration::from_secs(120)));
    assert!(!r.should_trigger_client_exit(60_000, Duration::from_secs(15), Duration::from_secs(120)));
    assert!(r.should_trigger_client_exit(136_000, Duration::from_secs(15), Duration::from_secs(120)));
    r.note_connected();
    assert!(r.disconnected_since_ms.is_none());

    // Dead-man health check detects fresh vs stale/stopped daemon status and log.
    std::fs::write(&log_file, "{}\n").unwrap();
    let fresh = DaemonStatus {
        pid: 42,
        state: "arbiter".into(),
        updated_ms: now_ms(),
        ticks: 10,
        reconnects: 0,
        guard_escapes: 0,
        stack_runs: 0,
        version: Some(crate::BUILD_VERSION.to_owned()),
        git_sha: Some(crate::GIT_SHA.to_owned()),
        exe_path: None,
        launch_args: Vec::new(),
        last_event: None,
        solar_system_id: Some(1),
        external_k: Some(2.7),
        character_name: None,
        at_rest: false,
        safe_to_restart: None,
        auto_update_state: None,
        auto_update_wait_reason: None,
        auto_update_checked_ms: None,
    };
    write_daemon_status(&status_file, &fresh);
    assert!(check_daemon_health(&status_file, Some(&log_file), 20).healthy);

    let stale = DaemonStatus {
        updated_ms: now_ms().saturating_sub(35_000),
        ..fresh.clone()
    };
    write_daemon_status(&status_file, &stale);
    assert!(!check_daemon_health(&status_file, Some(&log_file), 20).healthy);

    let stopped = DaemonStatus {
        state: "stopped".into(),
        ..fresh
    };
    write_daemon_status(&status_file, &stopped);
    assert!(!check_daemon_health(&status_file, Some(&log_file), 20).healthy);

    let _ = std::fs::remove_dir_all(&dir);
}

/// The files of a folder with what they hold, by their names.
fn files(dir: &Path) -> Vec<(String, String)> {
    let entries = std::fs::read_dir(dir).unwrap().map(|entry| entry.unwrap().path());
    let files = entries.filter(|path| path.is_file());
    let name = |path: &Path| path.file_name().unwrap().to_str().unwrap().to_owned();
    let mut files: Vec<_> = files.map(|path| (name(&path), std::fs::read_to_string(&path).unwrap())).collect();
    files.sort();
    files
}

#[test]
fn a_new_program_takes_the_place_of_the_old_one_which_can_come_back() {
    let dir = std::env::temp_dir().join(format!("gmind_replacement_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let (target, staged) = (dir.join("gmind"), dir.join("staged"));
    std::fs::write(&target, "v1").unwrap();
    std::fs::write(&staged, "v2").unwrap();
    let owned = |(name, text): &(&str, &str)| (name.to_string(), text.to_string());
    let holds = |files: &[(&str, &str)]| files.iter().map(owned).collect::<Vec<_>>();
    let (before, after) = (
        holds(&[("gmind", "v1"), ("staged", "v2")]),
        holds(&[("gmind", "v2"), ("gmind.bak", "v1"), ("staged", "v2")]),
    );

    let made = Replacement::make(&staged, &target).unwrap();
    assert_eq!((files(&dir), &made.backup_exe), (after.clone(), &dir.join("gmind.bak")));
    made.undo().unwrap();
    assert_eq!(files(&dir), before);
    // The next one takes the place of an old backup.
    Replacement::make(&staged, &target).unwrap();
    std::fs::write(&target, "v3").unwrap();
    Replacement::make(&staged, &target).unwrap();
    assert_eq!(files(&dir), holds(&[("gmind", "v2"), ("gmind.bak", "v3"), ("staged", "v2")]));

    // A folder is as hard to remove as the file of a program that runs on Windows.
    std::fs::remove_file(dir.join("gmind.bak")).unwrap();
    std::fs::create_dir(dir.join("gmind.bak")).unwrap();
    std::fs::write(dir.join("gmind.bak2"), "older").unwrap();
    std::fs::write(&target, "v1").unwrap();
    let made = Replacement::make(&staged, &target).unwrap();
    assert_eq!(files(&dir), holds(&[("gmind", "v2"), ("gmind.bak2", "v1"), ("staged", "v2")]));
    made.undo().unwrap();
    assert_eq!(files(&dir), before);

    // Whatever goes wrong, the old one is in its place.
    for (new, why) in [(dir.join("missing"), "not found"), (target.clone(), "same file"), (dir.clone(), "copying")] {
        let refused = Replacement::make(&new, &target).err().unwrap();
        assert!(format!("{refused:#}").contains(why), "{refused:#}");
        assert_eq!(files(&dir), before);
    }
    let refused = take_place(&dir.join("missing"), &target, &dir.join("aside")).unwrap_err();
    assert!(format!("{refused:#}").contains("missing"), "{refused:#}");
    assert_eq!(files(&dir), before);

    // Where there was none, there is none afterwards.
    std::fs::remove_file(&target).unwrap();
    Replacement::make(&staged, &target).unwrap().undo().unwrap();
    assert_eq!(files(&dir), holds(&[("staged", "v2")]));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Windows keeps the file of a program that runs from being removed or overwritten, but not from being renamed.
#[cfg(windows)]
#[test]
fn a_program_is_replaced_while_it_runs_and_while_another_runs_from_its_backup() {
    let dir = std::env::temp_dir().join(format!("gmind_running_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let (target, staged) = (dir.join("gmind.exe"), dir.join("staged.exe"));
    let ping = Path::new(&std::env::var("SystemRoot").unwrap()).join("System32").join("ping.exe");
    std::fs::copy(&ping, &target).unwrap();
    std::fs::copy(&ping, &staged).unwrap();
    let runs = |exe: &Path| {
        let mut runs = Command::new(exe);
        runs.args(["-n", "120", "127.0.0.1"]).stdout(Stdio::null()).spawn().unwrap()
    };

    let watcher = runs(&target);
    let first = Replacement::make(&staged, &target).unwrap();
    assert_eq!(first.backup_exe, dir.join("gmind.exe.bak"));
    let daemon = runs(&target);
    let second = Replacement::make(&staged, &target).unwrap();
    assert_eq!(second.backup_exe, dir.join("gmind.exe.bak2"));
    assert!(target.exists() && first.backup_exe.exists());
    second.undo().unwrap();
    assert!(target.exists() && !second.backup_exe.exists());
    for mut process in [watcher, daemon] {
        assert!(process.try_wait().unwrap().is_none(), "it runs on");
        process.kill().unwrap();
        process.wait().unwrap();
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn character_sheet_tracker_emits_exclusion_decisions_for_session_ascend_crown_and_memory() {
    let mut tracker = CharacterSheetTracker::default();

    // Initial snapshot emits session_start.
    let s1 = json!({
        "character_id": 1000001,
        "incarnation": "Shell Alpha",
        "crown": false,
        "crown_cooldown_seconds": 0.0,
        "skills": [
            {"name": "Navigation", "acquired": 1.2500001, "inherited": 0.5}
        ],
        "memories": [
            {"memory_id": 101, "title": "First Jump", "depth": {"Navigation": 0.25}, "on_crown": false}
        ],
        "character_memories": []
    });
    let ev1 = tracker.observe(&s1);
    assert_eq!(ev1.len(), 1);
    assert_eq!(ev1[0]["event_type"], "session_start");

    // Normal passive complexity growth emits NO exclusion decision.
    let s2 = json!({
        "character_id": 1000001,
        "incarnation": "Shell Alpha",
        "crown": false,
        "crown_cooldown_seconds": 0.0,
        "skills": [
            {"name": "Navigation", "acquired": 1.3754321, "inherited": 0.5}
        ],
        "memories": [
            {"memory_id": 101, "title": "First Jump", "depth": {"Navigation": 0.375}, "on_crown": false}
        ],
        "character_memories": []
    });
    assert!(tracker.observe(&s2).is_empty());

    // New memory card added without ascend emits memory_card_bought.
    let s3 = json!({
        "character_id": 1000001,
        "incarnation": "Shell Alpha",
        "crown": false,
        "crown_cooldown_seconds": 0.0,
        "skills": [
            {"name": "Navigation", "acquired": 1.3754321, "inherited": 0.8}
        ],
        "memories": [
            {"memory_id": 101, "title": "First Jump", "depth": {"Navigation": 0.375}, "on_crown": false},
            {"memory_id": 102, "title": "Bought Card", "depth": {"Navigation": 0.3}, "on_crown": false}
        ],
        "character_memories": []
    });
    let ev3 = tracker.observe(&s3);
    assert!(ev3.iter().any(|e| e["event_type"] == "memory_card_bought"), "{ev3:?}");

    // Crown woven (cooldown jumps) + fitted emits crown_woven and crown_fitted.
    let s4 = json!({
        "character_id": 1000001,
        "incarnation": "Shell Alpha",
        "crown": true,
        "crown_cooldown_seconds": 3600.0,
        "skills": [
            {"name": "Navigation", "acquired": 1.3754321, "inherited": 1.5}
        ],
        "memories": [
            {"memory_id": 101, "title": "First Jump", "depth": {"Navigation": 0.375}, "on_crown": true},
            {"memory_id": 102, "title": "Bought Card", "depth": {"Navigation": 0.3}, "on_crown": true}
        ],
        "character_memories": []
    });
    let ev4 = tracker.observe(&s4);
    assert!(ev4.iter().any(|e| e["event_type"] == "crown_woven"), "{ev4:?}");
    assert!(ev4.iter().any(|e| e["event_type"] == "crown_fitted"), "{ev4:?}");

    // Ascension banks memories into character_memories and starts a new incarnation.
    let s5 = json!({
        "character_id": 1000001,
        "incarnation": "Shell Beta",
        "crown": true,
        "crown_cooldown_seconds": 3540.0,
        "skills": [
            {"name": "Navigation", "acquired": 0.0, "inherited": 1.5}
        ],
        "memories": [],
        "character_memories": [
            {"memory_id": 101, "title": "First Jump", "depth": {"Navigation": 0.375}, "on_crown": true},
            {"memory_id": 102, "title": "Bought Card", "depth": {"Navigation": 0.3}, "on_crown": true}
        ]
    });
    let ev5 = tracker.observe(&s5);
    assert!(ev5.iter().any(|e| e["event_type"] == "ascend"), "{ev5:?}");

    // Pipe 1 event classification.
    assert_eq!(
        classify_skills_pipe_event("death_screen", &json!({})).unwrap()["event_type"],
        "death_screen"
    );
    assert_eq!(
        classify_skills_pipe_event(
            "notification",
            &json!({"title": "Ascension", "body": "You ascended to a fresh shell"})
        )
        .unwrap()["event_type"],
        "ascend"
    );
    assert_eq!(
        classify_skills_pipe_event(
            "game_message",
            &json!({"text": "Crown woven and placed in cargo"})
        )
        .unwrap()["event_type"],
        "crown_woven"
    );
    assert!(
        classify_skills_pipe_event("game_message", &json!({"text": "Ship stopping"})).is_none()
    );

    // Implant fit/remove tracking from character sheet and list_modules.
    let imp1 = json!({
        "character_id": 1000001,
        "incarnation": "Shell Beta",
        "implants": [{"type_name": "Neural Accelerator"}]
    });
    let _ = tracker.observe(&imp1);
    let imp2 = json!({
        "character_id": 1000001,
        "incarnation": "Shell Beta",
        "implants": []
    });
    let ev_imp = tracker.observe(&imp2);
    assert!(ev_imp.iter().any(|e| e["event_type"] == "implant_removed"), "{ev_imp:?}");

    let _ = tracker.observe_modules(&json!({"modules": []}));
    let ev_mod_imp = tracker.observe_modules(&json!({"modules": [
        {"module_id": 501, "type_name": "Mining Implant Mk1", "group": "Implant", "online": true}
    ]}));
    assert!(ev_mod_imp.iter().any(|e| e["event_type"] == "implant_fitted"), "{ev_mod_imp:?}");

    // Combat message parsing (taken vs dealt + kill).
    let taken = parse_combat_game_message(&json!({
        "kind": "combat",
        "text": "142 from Frail Mycena - Hits"
    }))
    .unwrap();
    assert_eq!(taken["direction"], "taken");
    assert_eq!(taken["damage"], 142.0);
    assert_eq!(taken["hit"], true);
    assert_eq!(taken["target_type"], "Frail Mycena");

    let dealt_kill = parse_combat_game_message(&json!({
        "kind": "combat",
        "text": "310 to Frail Mycena - Destroyed"
    }))
    .unwrap();
    assert_eq!(dealt_kill["direction"], "dealt");
    assert_eq!(dealt_kill["damage"], 310.0);
    assert_eq!(dealt_kill["kill"], true);

    // Someone else's miss names its shooter, and ours names the target.
    for (text, direction) in [
        ("Frail Mycena misses you completely", "taken"),
        ("Your 150mm Autocannon misses Frail Mycena completely", "dealt"),
    ] {
        let miss = parse_combat_game_message(&json!({"kind": "combat", "text": text})).unwrap();
        assert_eq!(miss["direction"], direction, "{text}");
        assert_eq!((&miss["hit"], &miss["damage"]), (&json!(false), &json!(0.0)), "{text}");
    }

    // Scan signatures summary & system security extraction.
    let scan_sum = summarize_scan_signatures(&json!({
        "signatures": [
            {"scan_id": 1, "title": "Garden", "bars": {"BASE": 1.0, "MASS": 0.8}, "distance": 50000.0},
            {"scan_id": 2, "title": "Unknown", "bars": {"BASE": 0.4}, "distance": 120000.0}
        ]
    }));
    assert_eq!(scan_sum["signatures_count"], 2);
    assert_eq!(scan_sum["signatures_resolved"], 1);
    assert_eq!(scan_sum["max_scan_strength"], 1.0);

    let (sys_name, sec, status) = extract_system_security(&json!({
        "title": "System Alpha",
        "chips": [
            {"label": "Security", "value": -0.5},
            {"label": "Status", "value": "PRISTINE"}
        ]
    }));
    assert_eq!(sys_name.as_deref(), Some("System Alpha"));
    assert_eq!(sec, Some(json!(-0.5)));
    assert_eq!(status.as_deref(), Some("PRISTINE"));
}

#[test]
fn contact_tracker_triggers_pre_hit_evade_and_hostile_pos_inside_15km_fcu_range() {
    let mut tracker = ContactTracker::default();
    let limits = SafetyLimits::default();
    let mut overlay = LocalOverlay::default();
    overlay.pilot_profiles.push(crate::overlay::PilotProfile {
        name: "NeutralCarebear".into(),
        tier: crate::overlay::PilotThreatTier::Neutral,
        cast_ability: crate::overlay::CastCapability::NonCaster,
        parked_radius_m: None,
        hours_played: None,
        notes: String::new(),
    });

    let make_snap = |name: &str, ball_id: &str, dist: f64, speed: f64| {
        let ship = crate::safety::NearbyShipSummary {
            pilot_id: None,
            ball_id: ball_id.into(),
            name: name.into(),
            ship_name: String::new(),
            type_name: "Hull".into(),
            distance_m: dist,
            speed_mps: speed,
            speed_known: true,
            closing: false,
            position: Some([dist, 0.0, 0.0]),
            npc: false,
            attacking_me: false,
            targeting_me: false,
            attacks_from_afar: false,
            friend: false,
            tribe_member: false,
            empty_hull: false,
            target_shield: None,
        };
        SafetySnapshot {
            friends: vec![],
            npcs: vec![],
            in_space: true,
            ship_ball_id: Some("self-1".into()),
            ship_name: "Self".into(),
            ship_type: "Hull".into(),
            solar_system_id: 1,
            position: Some([0.0, 0.0, 0.0]),
            velocity: [0.0; 3],
            speed: 0.0,
            max_speed: None,
            ship_radius_m: None,
            sublight_max_mps: None,
            tau_s: None,
            throttle: None,
            external_k: 2.7,
            internal_k: 40.0,
            overheat_at_k: 500.0,
            shell_points: 0.0,
            shell_points_cap: 100.0,
            heat_grace: 0.0,
            heat_armed: true,
            heat_triggered: false,
            heat_immune: false,
            strain_grace: 0.0,
            strain_armed: false,
            strain_triggered: false,
            corruption_grace: 0.0,
            corruption_armed: false,
            corruption_triggered: false,
            corruption_immune: false,
            hull_hp: 2100.0,
            hull_damage: 0.0,
            capacitor: 250.0,
            capacitor_capacity: 257.0,
            power_output: None,
            power_load: None,
            fuel_burn_per_minute: None,
            warp_burn_per_second: None,
            thermal_model: None,
            fuel: Some(500.0),
            fuel_capacity: Some(1500.0),
            fuel_missing_tank: false,
            c_fuel_bay_kg: 0.0,
            d_fuel_bay_kg: 0.0,
            fuel_by_tank: Vec::new(),
            danger: None,
            stronger: vec![],
            can_power_up: false,
            stranded: false,
            nearby_players: vec![ship.clone()],
            all_players: vec![ship],
            raid: None,
            raiders_are_dangerous: false,
            stands_raiders: false,
            hit_by_another: false,
            leap_out_mps: None,
            since_landing_s: None,
            aggressors: Vec::new(),
            left_only: false,
        }
    };

    // 1. Explicit Neutral at 14 km stays Watch (never triggers hostile evade).
    let snap_neutral = make_snap("NeutralCarebear", "p-neutral", 14_000.0, 0.0);
    let mut ws_neutral = ghost_world::WorldState::default();
    tracker.evaluate_tick(&snap_neutral, &limits, &overlay, &mut ws_neutral, None);
    assert!(!ws_neutral.threats.known_hostile_evade);

    // 2. Unprofiled unknown at 14 km (no hit yet, strict mode) triggers immediate evade + pos
    //    so EscapeMode Leaps clear past 15 km before an FCU quad-laser battery fires.
    let snap_unk = make_snap("UnknownHunter", "p-unk-1", 14_000.0, 0.0);
    let mut ws_unk = ghost_world::WorldState::default();
    tracker.evaluate_tick(&snap_unk, &limits, &overlay, &mut ws_unk, None);
    assert!(ws_unk.threats.known_hostile_evade);
    assert_eq!(ws_unk.threats.known_hostile_pos, Some([14_000.0, 0.0, 0.0]));

    // 3. Even with overlay.parked_ok = true, a moving unknown player at 14 km triggers evade.
    let mut parked_overlay = overlay.clone();
    parked_overlay.parked_ok = Some(true);
    let snap_moving = make_snap("FastUnknown", "p-unk-2", 14_000.0, 60.0);
    let mut ws_moving = ghost_world::WorldState::default();
    tracker.evaluate_tick(&snap_moving, &limits, &parked_overlay, &mut ws_moving, None);
    assert!(ws_moving.threats.known_hostile_evade);
    assert_eq!(
        ws_moving.threats.known_hostile_pos,
        Some([14_000.0, 0.0, 0.0])
    );

    // 4. With a Leap ready to get the ship away, none of them is a reason to leave.
    for mut snap in [snap_unk, snap_moving] {
        snap.danger = Some(Exposure::new(&snap.all_players, &limits.arms, 2_100.0, 4_000.0));
        let mut ws = ghost_world::WorldState::default();
        ContactTracker::default().evaluate_tick(&snap, &limits, &overlay, &mut ws, None);
        assert!(!ws.threats.known_hostile_evade, "{:?}", snap.nearby_players);
    }

    // 5. Without anything to get away with, only those who attack are.
    for (attacking, leave) in [(false, false), (true, true)] {
        let mut snap = make_snap("UnknownHunter", "p-unk-1", 2_000.0, 60.0);
        (snap.stranded, snap.all_players[0].attacking_me) = (true, attacking);
        let mut ws = ghost_world::WorldState::default();
        ContactTracker::default().evaluate_tick(&snap, &limits, &overlay, &mut ws, None);
        assert_eq!(ws.threats.known_hostile_evade, leave, "attacking: {attacking}");
    }

    // One who attacks from farther away than any weapon reaches is only watched, and told of once.
    for from_afar in [true, false] {
        let mut tracker = ContactTracker::default();
        for emitted in [u64::from(from_afar), 0] {
            let mut snap = make_snap("", "p-far", 178_500.0, 0.0);
            (snap.nearby_players, snap.all_players[0].attacks_from_afar) = (vec![], from_afar);
            let mut ws = ghost_world::WorldState::default();
            assert_eq!(tracker.evaluate_tick(&snap, &limits, &overlay, &mut ws, None), emitted, "{from_afar}");
            assert!(!ws.threats.known_hostile_evade);
            let level = tracker.seen.get("p-far").map(|contact| contact.last_level);
            assert_eq!(level, from_afar.then_some(ContactLevel::Watch));
        }
    }

    // 6. Three within reach are, until none of them could come in time.
    let mut tracker = ContactTracker::default();
    for (dist, leave) in [(3_000.0, true), (20_000.0, true), (36_000.0, false), (20_000.0, false)] {
        let mut snap = make_snap("Stranger", "p-0", dist, 0.0);
        let more = ["p-1", "p-2"].map(|id| {
            let mut ship = snap.all_players[0].clone();
            (ship.ball_id, ship.distance_m) = (id.into(), dist + 500.0);
            ship.position = Some([dist + 500.0, 0.0, 0.0]);
            ship
        });
        snap.all_players.extend(more);
        snap.danger = Some(Exposure::new(&snap.all_players, &limits.arms, 2_100.0, 4_000.0));
        let mut ws = ghost_world::WorldState::default();
        tracker.evaluate_tick(&snap, &limits, &overlay, &mut ws, None);
        assert_eq!(ws.threats.known_hostile_evade, leave, "{dist} m");
        let nearest = leave.then_some([dist, 0.0, 0.0]);
        assert_eq!(ws.threats.known_hostile_pos, nearest, "{dist} m");
    }
}

#[test]
fn contact_tracker_watches_parked_duel_harmless_pilot_within_fcu_range() {
    let arms: crate::group_fire::Arms =
        serde_json::from_str(r#"{"pilots": {"HarmlessPilot": {"Cutting Laser": 1}}}"#).unwrap();
    let policy = crate::duel::DuelPolicy::from_json_str(
        &json!({
            "schema": "ghost.duel_policy.v1",
            "us_hull_hp": 2_100.0,
            "ships": {
                "StarterHull": {"pilot": "HarmlessPilot", "loss_as_flown": 0.0},
                "MinorRiskHull": {"pilot": "MinorRiskPilot", "loss_as_flown": 0.05}
            }
        })
        .to_string(),
    )
    .unwrap();
    let limits = SafetyLimits {
        arms: std::sync::Arc::new(arms),
        duel_policy: Some(std::sync::Arc::new(policy)),
        player_clearance_m: 25_000.0,
        ..SafetyLimits::default()
    };
    let overlay = LocalOverlay::default();

    let make_snap = |name: &str, ship_name: &str, targeting: bool| {
        let ship = crate::safety::NearbyShipSummary {
            pilot_id: None,
            ball_id: "p-1".into(),
            name: name.into(),
            ship_name: ship_name.into(),
            type_name: "Starter".into(),
            npc: false,
            distance_m: 700.0,
            speed_mps: 0.0,
            speed_known: true,
            closing: false,
            targeting_me: targeting,
            attacking_me: false,
            attacks_from_afar: false,
            position: Some([700.0, 0.0, 0.0]),
            friend: false,
            tribe_member: false,
            empty_hull: false,
            target_shield: None,
        };
        SafetySnapshot {
            friends: vec![],
            npcs: vec![],
            in_space: true,
            ship_ball_id: Some("self-1".into()),
            ship_name: "Self".into(),
            ship_type: "Hull".into(),
            solar_system_id: 1,
            position: Some([0.0, 0.0, 0.0]),
            velocity: [0.0; 3],
            speed: 0.0,
            max_speed: None,
            ship_radius_m: None,
            sublight_max_mps: None,
            tau_s: None,
            throttle: None,
            external_k: 2.7,
            internal_k: 40.0,
            overheat_at_k: 500.0,
            shell_points: 0.0,
            shell_points_cap: 100.0,
            heat_grace: 0.0,
            heat_armed: true,
            heat_triggered: false,
            heat_immune: false,
            strain_grace: 0.0,
            strain_armed: false,
            strain_triggered: false,
            corruption_grace: 0.0,
            corruption_armed: false,
            corruption_triggered: false,
            corruption_immune: false,
            hull_hp: 2100.0,
            hull_damage: 0.0,
            capacitor: 250.0,
            capacitor_capacity: 257.0,
            power_output: None,
            power_load: None,
            fuel_burn_per_minute: None,
            warp_burn_per_second: None,
            thermal_model: None,
            fuel: Some(500.0),
            fuel_capacity: Some(1500.0),
            fuel_missing_tank: false,
            c_fuel_bay_kg: 0.0,
            d_fuel_bay_kg: 0.0,
            fuel_by_tank: Vec::new(),
            danger: None,
            stronger: vec![],
            can_power_up: false,
            stranded: false,
            nearby_players: vec![ship.clone()],
            all_players: vec![ship],
            raid: None,
            raiders_are_dangerous: false,
            stands_raiders: false,
            hit_by_another: false,
            leap_out_mps: None,
            since_landing_s: None,
            aggressors: Vec::new(),
            left_only: false,
        }
    };

    // Parked 0.7 km away with 0% duel loss and danger = None: Watch only, no known_hostile_evade.
    let mut tracker = ContactTracker::default();
    let mut ws = ghost_world::WorldState::default();
    tracker.evaluate_tick(
        &make_snap("HarmlessPilot", "StarterHull", false),
        &limits,
        &overlay,
        &mut ws,
        None,
    );
    assert!(!ws.threats.known_hostile_evade);
    assert_eq!(
        tracker.seen.get("p-1").map(|c| c.last_level),
        Some(ContactLevel::Watch)
    );

    // Targeting or nonzero duel loss still triggers known_hostile_evade.
    for (name, ship_name, targeting) in [
        ("HarmlessPilot", "StarterHull", true),
        ("MinorRiskPilot", "MinorRiskHull", false),
    ] {
        let mut tracker = ContactTracker::default();
        let mut ws = ghost_world::WorldState::default();
        tracker.evaluate_tick(
            &make_snap(name, ship_name, targeting),
            &limits,
            &overlay,
            &mut ws,
            None,
        );
        assert!(
            ws.threats.known_hostile_evade,
            "{name} (targeting={targeting}) must still trigger known_hostile_evade"
        );
    }
}

#[test]
fn relaunch_args_with_character_pins_missing_selector_and_preserves_explicit_ones() {
    let base: Vec<String> = ["daemon", "run", "--stack", "s.toml"]
        .into_iter()
        .map(String::from)
        .collect();
    assert_eq!(
        relaunch_args_with_character(&base, Some("Pilot One")),
        vec!["daemon", "run", "--stack", "s.toml", "--character", "Pilot One"]
    );
    let with_char: Vec<String> = ["--character", "Other", "daemon", "run"]
        .into_iter()
        .map(String::from)
        .collect();
    assert_eq!(
        relaunch_args_with_character(&with_char, Some("Pilot One")),
        with_char
    );
    let with_pid: Vec<String> = ["--pid", "1234", "daemon", "run"]
        .into_iter()
        .map(String::from)
        .collect();
    assert_eq!(
        relaunch_args_with_character(&with_pid, Some("Pilot One")),
        with_pid
    );
}

#[test]
fn contact_tracker_watches_unarmed_player_at_rest_and_evades_on_close_lock_or_fire() {
    let arms: Arc<crate::group_fire::Arms> = Arc::new(
        serde_json::from_str(r#"{"pilots": {"Rookie": {}}}"#).unwrap(),
    );
    let overlay = LocalOverlay::default();
    let limits = SafetyLimits {
        arms,
        ..SafetyLimits::default()
    };

    let make_snap = |dist: f64, speed: f64, targeting_me: bool, attacking_me: bool| {
        let mut snap = crate::safety::snapshot_from_values(
            &serde_json::json!({"in_space": true, "ball_id": "self-1", "position": [0.0, 0.0, 0.0], "speed": 0.0}),
            &serde_json::json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
            &serde_json::json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
            &serde_json::json!({"hull_hp": 2_100.0, "hull_damage": 1_100.0}),
            &serde_json::json!({"ships": [{
                "ball_id": "p-rookie",
                "pilot_name": "Rookie",
                "pilot_id": 42001,
                "name": "Starter",
                "type_name": "Assembly",
                "npc": false,
                "distance": dist,
                "speed": speed,
                "targeting_me": targeting_me,
                "attacking_me": attacking_me
            }]}),
            &limits,
        );
        for p in &mut snap.nearby_players {
            p.position = Some([dist, 0.0, 0.0]);
        }
        for p in &mut snap.all_players {
            p.position = Some([dist, 0.0, 0.0]);
        }
        snap
    };

    // 1. Resting unarmed player at 5,748 m (tier unknown, no Leap / danger=None): Watch only, no evade.
    let mut tracker = ContactTracker::default();
    let snap_rest = make_snap(5_748.0, 0.0, false, false);
    let mut ws_rest = ghost_world::WorldState::default();
    tracker.evaluate_tick(&snap_rest, &limits, &overlay, &mut ws_rest, None);
    assert!(!ws_rest.threats.known_hostile_evade, "resting unarmed player must not trigger escape");
    assert_eq!(tracker.seen.get("p-rookie").map(|c| c.last_level), Some(ContactLevel::Watch));

    // 2. As soon as they close in (5,748 m -> 5,650 m): present rules apply and evade triggers.
    let snap_close = make_snap(5_650.0, 40.0, false, false);
    let mut ws_close = ghost_world::WorldState::default();
    tracker.evaluate_tick(&snap_close, &limits, &overlay, &mut ws_close, None);
    assert!(ws_close.threats.known_hostile_evade, "closing unarmed player must trigger evade");

    // 3. Locking or firing immediately triggers evade even while speed is 0.
    for (label, lock, fire) in [("lock", true, false), ("fire", false, true)] {
        let mut t = ContactTracker::default();
        let snap = make_snap(5_748.0, 0.0, lock, fire);
        let mut ws = ghost_world::WorldState::default();
        t.evaluate_tick(&snap, &limits, &overlay, &mut ws, None);
        assert!(ws.threats.known_hostile_evade, "unarmed player must trigger evade on {label}");
    }
}

#[test]
fn daemon_status_at_rest_defaults_false_and_roundtrips_json() {
    let mut st = DaemonStatus::for_current_process("arbiter", 0, None);
    assert!(!st.at_rest);
    let raw = serde_json::to_string(&st).unwrap();
    assert!(raw.contains("\"at_rest\":false"), "{raw}");

    st.at_rest = true;
    let raw_rest = serde_json::to_string(&st).unwrap();
    assert!(raw_rest.contains("\"at_rest\":true"), "{raw_rest}");
    let parsed: DaemonStatus = serde_json::from_str(&raw_rest).unwrap();
    assert!(parsed.at_rest);

    // Backwards-compatible parsing when older daemon.status.json omits at_rest.
    let legacy = r#"{"pid":1,"state":"arbiter","updated_ms":1,"ticks":1,"reconnects":0,"guard_escapes":0,"stack_runs":0}"#;
    let parsed_legacy: DaemonStatus = serde_json::from_str(legacy).unwrap();
    assert!(!parsed_legacy.at_rest);
}

#[test]
fn hung_control_loop_exits_and_fails_step_on_restart() {
    if let Ok(child_dir) = std::env::var("GMIND_TEST_HANG_CHILD_DIR") {
        let dir = PathBuf::from(child_dir);
        let sink = LogSink::spawn(dir.join("watch.ndjson"), "hang-test").unwrap();
        sink.pulse();
        sink.set_loop_step("stuck-mission", "cast", "carry_out");
        sink.arm_loop_watchdog(
            Duration::from_millis(200),
            Some(dir.join("daemon_hung.json")),
            CONTROL_LOOP_HUNG_EXIT_CODE,
        );
        std::thread::sleep(Duration::from_secs(15));
        panic!("watchdog did not end hung process");
    }

    let dir = temp_dir("loop_hang");
    let state_path = dir.join("daemon_state.json");
    let hung_path = dir.join("daemon_hung.json");
    let log_path = dir.join("watch.ndjson");

    let mission = crate::step::parse_mission_str(r#"[{"do": "undock"}]"#).unwrap();
    let mut goal =
        crate::arbiter::mission_to_active_goal("stuck-mission", 1, "abc123", &mission).unwrap();
    goal.order_id = Some("ord-hung-1".to_owned());
    let mut state =
        crate::arbiter::ArbiterState { file: Some(state_path.clone()), ..Default::default() };
    state.goals.push(goal);
    state.save().unwrap();

    let exe = std::env::current_exe().unwrap();
    let started = Instant::now();
    let status = std::process::Command::new(exe)
        .args([
            "--exact",
            "daemon::tests::hung_control_loop_exits_and_fails_step_on_restart",
            "--nocapture",
        ])
        .env("GMIND_TEST_HANG_CHILD_DIR", &dir)
        .status()
        .unwrap();
    let elapsed = started.elapsed();

    assert_eq!(status.code(), Some(CONTROL_LOOP_HUNG_EXIT_CODE));
    assert!(elapsed < Duration::from_secs(10), "hung process took {elapsed:?} to exit");

    let watch = std::fs::read_to_string(&log_path).unwrap();
    assert!(watch.contains("control_loop_hung"), "{watch}");
    assert!(watch.contains(r#""step":"cast""#), "{watch}");
    assert!(watch.contains(r#""computation":"carry_out""#), "{watch}");
    assert!(watch.contains(r#""goal_id":"stuck-mission""#), "{watch}");
    assert!(hung_path.exists(), "daemon_hung.json marker missing");

    let marker = crate::telemetry::operations::take_hung_marker(&hung_path).unwrap();
    assert!(!hung_path.exists(), "marker must be consumed on restart");
    assert_eq!(marker.goal_id.as_deref(), Some("stuck-mission"));
    assert_eq!(marker.step.as_deref(), Some("cast"));
    assert_eq!(marker.computation, "carry_out");

    let sink = LogSink::spawn(&log_path, "hang-recover").unwrap();
    let mut restarted = crate::arbiter::ArbiterState {
        file: Some(state_path.clone()),
        ..crate::arbiter::ArbiterState::load(&state_path).unwrap()
    };
    assert!(crate::session::recover_hung_step(&mut restarted, &marker, Some(&sink)));
    sink.flush();

    assert!(restarted.goals.is_empty(), "hung goal must not be restarted");
    assert_eq!(
        restarted.failed_missions.get("stuck-mission:abc123").map(String::as_str),
        Some(HUNG_STEP_REASON)
    );
    let outcome = restarted.order_outcomes.get("ord-hung-1").expect("script order outcome recorded");
    assert_eq!(outcome.state, crate::script_ipc::OrderState::Failed);
    assert_eq!(outcome.text, HUNG_STEP_REASON);

    let reloaded = crate::arbiter::ArbiterState::load(&state_path).unwrap();
    assert!(reloaded.goals.is_empty());
    assert_eq!(
        reloaded.failed_missions.get("stuck-mission:abc123").map(String::as_str),
        Some(HUNG_STEP_REASON)
    );

    let _ = std::fs::remove_dir_all(&dir);
}
