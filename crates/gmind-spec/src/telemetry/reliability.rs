use super::*;
use crate::daemon_core::EventSignals;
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
fn flush_within_returns_promptly_when_writer_is_stalled_or_queue_is_full() {
    // 1. Stalled writer (nobody reads rx): flush_within stops at its limit instead of waiting 15 s.
    let (stalled, _rx_stalled) = paused_writer(256);
    stalled.write("decision", "daemon_disconnected", json!({}));
    let t0 = std::time::Instant::now();
    stalled.flush_within(Duration::from_millis(50));
    assert!(
        t0.elapsed() < Duration::from_secs(1),
        "flush_within waited {:?} on stalled writer",
        t0.elapsed()
    );

    // 2. Full queue with stalled writer: flush_within returns immediately without spinning.
    let (full, _rx_full) = paused_writer(4);
    for _ in 0..8 {
        full.write("decision", "mode", json!({}));
    }
    let t1 = std::time::Instant::now();
    full.flush_within(Duration::from_secs(5));
    assert!(
        t1.elapsed() < Duration::from_millis(200),
        "flush_within blocked {:?} on full queue",
        t1.elapsed()
    );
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
    fn a_log_goes_aside_under_the_day_of_its_first_record_as_soon_as_it_can() {
        let dir = tempfile::tempdir().unwrap();
        let open = || {
            let log = DayLog::open(dir.path().join("watch.ndjson")).unwrap();
            Writer { path: log.path.clone(), log: Some(log), source: Arc::default(), retry: None }
        };
        let write = |writer: &mut Writer, days: f64, name: &str| {
            let ts_ms = (days * DAY_MS as f64) as u64;
            writer.write(Entry {
                ts_us: ts_ms * 1000,
                session: 1,
                asset: 0,
                seq: 1,
                kind: "meta".into(),
                name: name.into(),
                fields: json!({}),
            });
        };
        let names = |file: &str| -> Vec<String> {
            let log = std::fs::read_to_string(dir.path().join(file)).unwrap_or_default();
            let records = log.lines().map(|line| serde_json::from_str::<Value>(line).unwrap());
            records.map(|record| record["name"].as_str().unwrap().to_owned()).collect()
        };
        let mut first = open();
        write(&mut first, 20_000.4, "start");
        write(&mut first, 20_000.5, "a");
        let mut second = open();
        // The file cannot take the name of a folder.
        let in_the_way = dir.path().join("watch-2024-10-04.ndjson");
        std::fs::create_dir(&in_the_way).unwrap();
        write(&mut first, 20_001.1, "b");
        std::fs::remove_dir(&in_the_way).unwrap();
        write(&mut first, 20_001.2, "c");
        write(&mut first, 20_000.9, "late");
        assert_eq!(names("watch-2024-10-04.ndjson"), ["start", "a", "b"]);
        assert_eq!(names("watch.ndjson"), ["start", "c", "late"], "the new file repeats the daemon's start");
        // A daemon that has the old file open goes on in the new one, and so does one that starts on the same day.
        write(&mut second, 20_001.3, "d");
        write(&mut open(), 20_001.4, "e");
        // The day is that of "c", whenever the file was changed last and whenever the daemon started.
        write(&mut open(), 20_003.5, "f");
        assert_eq!(names("watch-2024-10-04.ndjson"), ["start", "a", "b"]);
        assert_eq!(names("watch-2024-10-05.ndjson"), ["start", "c", "late", "d", "e"]);
        assert_eq!(names("watch.ndjson"), ["f"]);
    }
