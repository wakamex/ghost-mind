use super::*;
use crate::daemon::EventSignals;
use gmind_client::{GameError, MockClient};

fn paused_writer(capacity: usize) -> (LogSink, mpsc::Receiver<WriterMsg>) {
    let (tx, rx) = mpsc::channel(capacity);
    (LogSink { tx, source: Arc::default() }, rx)
}

fn drain(rx: &mut mpsc::Receiver<WriterMsg>) -> Vec<Entry> {
    let mut entries = Vec::new();
    while let Ok(WriterMsg::Entry(e)) = rx.try_recv() {
        entries.push(e);
    }
    entries
}

#[test]
fn delayed_writer_keeps_source_clock_sequence_and_game_clock() {
    let (log, mut rx) = paused_writer(256);
    let first = now_us();
    log.event_at(first, "jumped", json!({"a":1}), Some(123.125));
    log.clone().write("decision", "next", json!({}));
    std::thread::sleep(Duration::from_millis(12));
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("watch.ndjson");
    let mut writer = Writer { path: path.clone(), log: None, retry: None, source: log.source.clone() };
    for e in drain(&mut rx) {
        writer.write(e);
    }
    let rows: Vec<Value> =
        std::fs::read_to_string(path).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(rows[0]["ts_us"], first);
    assert_eq!(rows[0]["ts_ms"], first / 1000);
    assert_eq!(rows[0]["game_time"], 123.125);
    assert!(log.last_write_ms() > first / 1000);
    assert_eq!((rows[0]["seq"].as_u64(), rows[1]["seq"].as_u64()), (Some(1), Some(2)));
}

#[tokio::test]
async fn saturation_reserves_safety_capacity_without_waiting_for_the_writer() {
    let (log, mut rx) = paused_writer(132);
    for _ in 0..1000 {
        log.write("poll", "sample", Value::Null);
    }
    assert_eq!(log.dropped_count(), 996);
    let signals = EventSignals::new();
    signals.ingest(&json!({"event":"hull_critical","payload":{}}), Some(&log));
    assert!(signals.tells_of_hull_low());
    log.write("operation", "mission_failed", json!({}));
    let kept = drain(&mut rx);
    assert_eq!(kept[4].seq, 1001);
    assert_eq!(kept[5].name, "mission_failed");
    log.write("decision", "next", json!({}));
    let kept = drain(&mut rx);
    assert_eq!(kept[0].name, "telemetry_dropped");
    assert_eq!(kept[0].fields["payload"]["dropped"], 996);
    assert_eq!(kept[1].seq, 1004);
    for _ in 0..132 {
        log.write("operation", "step_entered", json!({}));
    }
    let mut game = MockClient::new();
    game.set_holds_lease(true).set_default("stop", json!({"ok":true}));
    let mut client = LoggingClient::new(game, log.clone());
    let start = std::time::Instant::now();
    for _ in 0..100 {
        assert!(client.call("stop", json!({})).await.is_ok());
        signals.ingest(&json!({"event":"attacked_by","payload":{}}), Some(&log));
        assert!(signals.take_under_fire());
    }
    assert!(start.elapsed() < Duration::from_secs(1));
    assert!(log.source.critical_dropped.load(Ordering::Relaxed) >= 100);
    drop(rx);
    let before = log.dropped_count();
    log.write("meta", "end", json!({}));
    assert!(log.dropped_count() > before);
}

#[test]
fn bad_log_path_does_not_fail_piloting() {
    let dir = tempfile::tempdir().unwrap();
    let log = LogSink::spawn(dir.path(), "test").unwrap();
    log.write("operation", "mission_started", json!({}));
    log.flush();
    assert!(log.source.write_errors.load(Ordering::Relaxed) >= 2);
    assert_eq!(log.last_write_ms(), 0);
}

#[test]
fn heartbeat_separates_controller_writer_connection_and_lease() {
    let (log, mut rx) = paused_writer(256);
    log.connected("pilot");
    log.ship(42);
    log.ship(42);
    log.lease("held", "pilot");
    log.pulse();
    log.heartbeat();
    log.source.health.controller_ms.store(now_ms() - 11000, Ordering::Relaxed);
    log.source.last_write.store(now_ms(), Ordering::Relaxed);
    log.heartbeat();
    log.lease("lost", "pilot");
    log.disconnected();
    log.heartbeat();
    log.connected("replacement");
    log.ship(43);
    log.lease("held", "replacement");
    let rows = drain(&mut rx);
    let beats: Vec<_> = rows.iter().filter(|e| e.name == "heartbeat").map(|e| &e.fields["payload"]).collect();
    assert_eq!(beats[0]["controller_status"], "running");
    assert_eq!(beats[1]["controller_status"], "stale");
    assert_eq!(beats[1]["writer_status"], "writing");
    assert_eq!(beats[2]["connected"], false);
    assert_eq!(beats[2]["state"]["waiting_reason"], "disconnection");
    assert_eq!(rows.iter().filter(|e| e.name == "controller_handover").count(), 3);
    let ships: Vec<_> = rows.iter().filter(|e| e.name == "ship_changed").collect();
    assert_eq!(ships.len(), 2);
    assert_ne!(ships[0].session, ships[1].session);
    assert_eq!(ships[1].fields["payload"]["previous_asset_id"], "42");
    assert!(rows.iter().any(|e| e.name == "reconnected"));
}

#[test]
fn process_restart_preserves_producer_but_changes_boot() {
    const KEY: &str = "GMIND_TEST_BOOT_LOG";
    if let Some(path) = std::env::var_os(KEY) {
        LogSink::spawn(path, "test").unwrap().flush();
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("watch.ndjson");
    for _ in 0..2 {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "telemetry::reliability::process_restart_preserves_producer_but_changes_boot"])
            .env(KEY, &path)
            .status()
            .unwrap();
        assert!(status.success());
    }
    let rows: Vec<Value> =
        std::fs::read_to_string(path).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0]["producer_id"], rows[1]["producer_id"]);
    assert_ne!(rows[0]["boot_id"], rows[1]["boot_id"]);
    assert_ne!(rows[0]["session_id"], rows[1]["session_id"]);
    assert_eq!(rows[1]["seq"], 1);
}

#[tokio::test]
async fn failed_command_and_retry_have_distinct_response_intervals() {
    let (log, mut rx) = paused_writer(256);
    let mut game = MockClient::new();
    game.set_holds_lease(true).push_error("stop", GameError::new(-32000, "busy", "busy")).push_reply("stop", json!({}));
    let mut client = LoggingClient::new(game, log);
    assert!(client.call("stop", json!({})).await.is_err());
    client.call("stop", json!({})).await.unwrap();
    let rows = drain(&mut rx);
    let waits: Vec<_> =
        rows.iter().filter(|r| r.name == "wait_entered").map(|r| &r.fields["payload"]["wait_id"]).collect();
    assert_eq!(waits.len(), 2);
    assert_ne!(waits[0], waits[1]);
    for wait in waits {
        assert!(rows.iter().any(|r| r.name == "wait_exited" && r.fields["payload"]["wait_id"] == *wait));
    }
    assert!(rows.iter().any(|r| r.name == "command_failed" && r.fields["payload"]["failure"]["reason"] == "busy"));
    assert!(rows.iter().any(|r| r.name == "command_accepted"));
}

#[test]
fn heartbeat_reports_overlapping_activity_and_clears_ended_waits() {
    let (log, mut rx) = paused_writer(256);
    log.connected("pilot");
    let poll = |name: &str, result: Value| log.write_poll(name, &json!({}), &Ok(result), Duration::ZERO);
    poll("get_ship_state", json!({"ship_item_id":10,"speed":8}));
    poll("get_beam_state", json!({"firing":true}));
    poll("list_industry", json!({"modules":[{"module_id":4,"job":{"state":"running"}}]}));
    poll(
        "list_abilities",
        json!({"modules":[{"module_id":5,"name":"Section Repair Unit",
        "abilities":[{"ability":"deactivate_effect","usable":true}]}]}),
    );
    let cargo = Interval::new(&log, Wait::CommandResponse, json!({"command":"take"}));
    let combat = Interval::new(&log, Wait::CommandResponse, json!({"command":"fire_weapon"}));
    log.heartbeat();
    drop((cargo, combat));
    log.heartbeat();
    let entries = drain(&mut rx);
    let beats: Vec<_> = entries.iter().filter(|e| e.name == "heartbeat").map(|e| &e.fields["payload"]).collect();
    let active = beats[0]["state"]["active_slots"].as_array().unwrap();
    for name in ["motion", "mining", "production", "repair", "take", "fire_weapon"] {
        assert!(active.iter().any(|s| s["activity"] == name), "{name} absent from {active:?}");
    }
    assert_eq!(beats[1]["in_flight"], json!([]));
    assert_eq!(beats[1]["state"]["active_slots"].as_array().unwrap().len(), 4);
}

#[test]
fn heartbeat_worker_does_not_refresh_the_controller_clock() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("watch.ndjson");
    let log = LogSink::spawn(&path, "test").unwrap();
    log.connected("test");
    let start = std::time::Instant::now();
    loop {
        std::thread::sleep(Duration::from_millis(50));
        let text = std::fs::read_to_string(&path).unwrap_or_default();
        let beats: Vec<_> = text
            .lines()
            .filter_map(|line| serde_json::from_str::<Value>(line).ok())
            .filter(|r| r["name"] == "heartbeat")
            .collect();
        if beats.len() >= 2 {
            assert_eq!(beats[1]["payload"]["controller_status"], "unknown");
            assert_eq!(beats[1]["payload"]["last_observation_us"], Value::Null);
            assert!(start.elapsed() >= Duration::from_millis(1700));
            break;
        }
        assert!(start.elapsed() < Duration::from_secs(6));
    }
}

#[test]
fn lease_hold_and_safety_preemption_resume_before_a_terminal_timeout() {
    use crate::arbiter::tests::{goal_of, ship_at_rest, world_of};
    let (log, mut rx) = paused_writer(256);
    let world = world_of(ship_at_rest());
    let mut goals = [goal_of(r#"[{"do":"undock"}]"#)];
    let mut state = Operations::default();
    state.sync(&mut goals, Some(&log), false);
    let proposal = goals[0].tick(&world);
    state.tick(&goals[0], 0, &proposal, &world);
    state.block("mission", Wait::WriterLease, json!({"requires":"writer_lease"}));
    state.pause(&goals, Wait::SafetyIntervention);
    let crate::arbiter::GoalTick::Propose(orders) = proposal else { panic!("expected undock") };
    let action = state.begin(&orders[0], &log);
    action.finish(&Err(anyhow::anyhow!("timed out")));
    state.fail("mission", "timed out");
    let rows = drain(&mut rx);
    for name in [
        "mission_blocked",
        "mission_unblocked",
        "mission_preempted_by_safety",
        "mission_paused",
        "mission_resumed",
        "step_blocked",
        "step_resumed",
        "step_timed_out",
        "mission_failed",
    ] {
        assert!(rows.iter().any(|r| r.name == name), "{name}");
    }
    assert_eq!(rows.last().unwrap().fields["payload"]["failure_code"], "timeout");
}

#[test]
fn activity_changed_emits_at_start_names_waits_and_dates_back_unexplained_stops() {
    use crate::arbiter::tests::{goal_of, ship_at_rest, world_of};

    let (log, mut rx) = paused_writer(256);
    let mut ops = Operations::default();
    let mut world = world_of(ship_at_rest());
    world.now_ms = 100_000;

    // 1. Right after start with no mission -> emits activity_changed class=no_mission immediately.
    ops.sample(&log, "Rest", &world, false, false, false, 50.0);
    let r1: Vec<_> = drain(&mut rx)
        .into_iter()
        .filter(|r| r.name == "activity_changed")
        .collect();
    assert_eq!(r1.len(), 1);
    assert_eq!(r1[0].fields["payload"]["class"], "no_mission");
    assert!(r1[0].fields["payload"].get("reason").is_none());
    assert!(r1[0].fields["payload"].get("goal_id").is_none());
    assert!(r1[0].fields["payload"]["since_ms"].is_u64());

    // 2. Running printer on hull counts as active even when speed is 0.
    world.industry.insert(
        "Emergency Printer".into(),
        crate::arbiter::IndustrySlot {
            module_id: json!(501),
            type_name: "Emergency Printer".into(),
            state: crate::arbiter::IndustryJobState::Running,
            recipe_id: Some(69),
            is_refiner: false,
            online: true,
        },
    );
    ops.sample(&log, "Rest", &world, false, false, false, 50.0);
    let r2: Vec<_> = drain(&mut rx)
        .into_iter()
        .filter(|r| r.name == "activity_changed")
        .collect();
    assert_eq!(r2.len(), 1);
    assert_eq!(r2[0].fields["payload"]["class"], "active");
    assert_eq!(r2[0].fields["payload"]["active_slots"][0]["slot"], "printer");
    world.industry.clear();
    log.activity_poll(150_000_000, "list_industry", &json!({"modules": []}));

    // 3. On a mission with CommandResponse / GameEvent intervals: NOT counted as planned waits!
    let mut goals = [goal_of(r#"[{"do":"travel","point":[1000.0,0.0,0.0]}]"#)];
    goals[0].id = "m-1".into();
    ops.sync(&mut goals, Some(&log), false);
    let _cmd_iv = Interval::new(&log, Wait::CommandResponse, json!({"command": "get_ship_state"}));
    let _ev_iv = Interval::new(&log, Wait::GameEvent, json!({"events": ["collision"]}));
    assert!(
        !log.flight_watch().planned_wait_active,
        "CommandResponse and GameEvent must not set planned_wait_active"
    );

    // 4. Shield cooldown via P1:shield (or planned_wait_for("shield_cooldown")) -> waiting with reason=shield_cooldown.
    log.activity_poll(
        200_000_000,
        "list_abilities",
        &json!({"modules": [{"module_id": 91, "name": "Displacement Shield", "active": false, "cooldown": true}]}),
    );
    ops.sample_beside(&log, "P1:shield", false, 50.0, 200_000);
    let r3: Vec<_> = drain(&mut rx)
        .into_iter()
        .filter(|r| r.name == "activity_changed")
        .collect();
    assert_eq!(r3.last().unwrap().fields["payload"]["class"], "waiting");
    assert_eq!(r3.last().unwrap().fields["payload"]["reason"], "shield_cooldown");
    assert_eq!(r3.last().unwrap().fields["payload"]["goal_id"], "P1:shield");

    // Clear shield cooldown, trigger cast charging -> waiting with reason=cast_charging.
    log.activity_poll(
        201_000_000,
        "list_abilities",
        &json!({"modules": [{"module_id": 91, "name": "Displacement Shield", "active": false, "cooldown": false}]}),
    );
    log.activity_poll(201_000_000, "get_cast_status", &json!({"charging": true}));
    ops.sample_beside(&log, "m-1", false, 50.0, 201_000);
    let r4: Vec<_> = drain(&mut rx)
        .into_iter()
        .filter(|r| r.name == "activity_changed")
        .collect();
    assert_eq!(r4.last().unwrap().fields["payload"]["class"], "waiting");
    assert_eq!(r4.last().unwrap().fields["payload"]["reason"], "cast_charging");
    assert_eq!(r4.last().unwrap().fields["payload"]["goal_id"], "m-1");

    // Module work RPC -> waiting with reason=module_work.
    log.activity_poll(240_000_000, "install_exterior_module", &json!({"ok": true}));
    ops.sample_beside(&log, "m-1", false, 50.0, 240_000);
    let r5: Vec<_> = drain(&mut rx)
        .into_iter()
        .filter(|r| r.name == "activity_changed")
        .collect();
    assert_eq!(r5.last().unwrap().fields["payload"]["class"], "waiting");
    assert_eq!(r5.last().unwrap().fields["payload"]["reason"], "module_work");

    // 5. After module_work window expires, parked on a non-shield step (even if shield is on post-drop
    //    cooldown) -> stays quiet during 5 s grace (260_000 -> 264_000), then emits class=unexplained
    //    at 266_000 with since_ms dated back to 260_000 and no reason field.
    log.activity_poll(
        259_000_000,
        "list_abilities",
        &json!({"modules": [{"module_id": 91, "name": "Displacement Shield", "active": false, "cooldown": true}]}),
    );
    ops.sample_beside(&log, "m-1", false, 50.0, 260_000);
    ops.sample_beside(&log, "m-1", false, 50.0, 264_000);
    let during_grace: Vec<_> = drain(&mut rx)
        .into_iter()
        .filter(|r| r.name == "activity_changed")
        .collect();
    assert!(
        during_grace.is_empty(),
        "must not flicker unexplained before grace: got {} records",
        during_grace.len()
    );

    ops.sample_beside(&log, "m-1", false, 50.0, 266_000);
    let r6_all = drain(&mut rx);
    let r6: Vec<_> = r6_all
        .iter()
        .filter(|r| r.name == "activity_changed")
        .collect();
    assert_eq!(r6.len(), 1);
    assert_eq!(r6[0].fields["payload"]["class"], "unexplained");
    assert_eq!(r6[0].fields["payload"]["since_ms"], 260_000);
    assert_eq!(r6[0].fields["payload"]["goal_id"], "m-1");
    assert!(r6[0].fields["payload"].get("reason").is_none());
    let stops: Vec<_> = r6_all
        .iter()
        .filter(|r| r.kind == "decision" && r.name == "unexplained_stop")
        .collect();
    assert_eq!(stops.len(), 1, "entering unexplained must emit one unexplained_stop diagnostic");
    assert_eq!(stops[0].fields["payload"]["goal_id"], "m-1");
    assert_eq!(stops[0].fields["payload"]["since_ms"], 260_000);

    // 6. planned_wait_with records paired wait_entered and wait_exited with reason, until, and
    //    expected_duration_ms, and classifies the ship as waiting while held.
    {
        let _guard = log.planned_wait_with("cooldown", "shield_ready", Some(66_000));
        ops.sample_beside(&log, "m-1", false, 50.0, 270_000);
    }
    let r7 = drain(&mut rx);
    let entered = r7
        .iter()
        .find(|r| r.kind == "operation" && r.name == "wait_entered")
        .expect("planned_wait_with must emit operation/wait_entered");
    assert_eq!(entered.fields["payload"]["reason"], "cooldown");
    assert_eq!(entered.fields["payload"]["until"], "shield_ready");
    assert_eq!(entered.fields["payload"]["expected_duration_ms"], 66_000);
    let exited = r7
        .iter()
        .find(|r| r.kind == "operation" && r.name == "wait_exited")
        .expect("dropping PlannedWaitGuard must emit operation/wait_exited");
    assert_eq!(exited.fields["payload"]["wait_id"], entered.fields["payload"]["wait_id"]);
    assert_eq!(exited.fields["payload"]["reason"], "cooldown");
}
