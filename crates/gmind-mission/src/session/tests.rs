//! Tests of the daemon's loop. Most of them run whole sessions against a simulated game.

use super::*;
use crate::NearbyShipSummary;
use crate::arbiter::tests::{prints, temp_dir};
use crate::daemon::{
    DAEMON_LEASE_RENEW_S, DEFAULT_DEADMAN_TIMEOUT_S, PluginHook, write_park_request, write_stop_request,
};
use crate::exec::gun_game::{Gun, Npc};
use crate::exec::hunter_game::GameHunter;
use ghost_world::hunter::HunterShip;
use crate::exec::leap::ACROSS_THE_NOSE;
use crate::exec::leap_game::{
    Change, Changes, Corruption, FuelStock, LeapGame, PRINTER_ID, RAILGUN_ID, Refiner, RepairUnit, SECOND_RAILGUN_ID,
    SYS_A, SYS_B, Shield, heard, listen,
};
use crate::fuel::RECIPE_FIELD_FUEL_ID;
use crate::mission::{Mission, declared};
use crate::overlay::LocalOverlay;
use crate::plan::{ExecutionPlan, apply_plan, build_plan};
use crate::runner::{RunReport, run_mission, run_missions};
use crate::stack::{StackedMission, load_stacked_missions_from_file, merge_mission_stack};
use crate::step::parse_mission_str;
use crate::telemetry::LoggingClient;
use ghost_world::atlas::WreckField;
use ghost_world::shapes::{add, dot, normalize, scale};
use gmind_client::{GameError, MockClient};
use std::collections::{BTreeMap, HashSet};
use std::time::Duration;

/// A session that has just begun, aboard a ship at rest in shade.
async fn begin<'a>(game: &'a mut LeapGame, config: &'a DaemonConfig, overlay: &LocalOverlay) -> Session<'a, LeapGame> {
    let (options, signals) = (RunOptions::by(overlay.clone()), Arc::clone(&game.signals));
    let stack = StackWatch::new(config.stack_file.clone());
    Session::begin(game, Some(config), stack, &options, 0, signals, LeaseHeartbeat::new()).await
}

fn in_folder(tag: &str) -> (PathBuf, DaemonConfig) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "gmind_session_{tag}_{}_{}_{}",
        std::process::id(),
        now_ms(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let mut config = DaemonConfig::with_defaults(dir.join("stack.toml")).unwrap();
    (config.control_file, config.status_file) = (dir.join("control.json"), dir.join("status.json"));
    (config.atlas_path, config.overlay_path) = (None, None);
    (dir, config)
}


mod arbiter;
mod creche_routes;
mod escape;
mod fight;
mod machines;
mod rounds;
mod routes;
mod runs;
mod script;

use escape::game_beside_a_raider;
use fight::{RAIDER_HITS, attacked, fight_policy, watch_by_policy};
use machines::{game_with_far_shade, strong_raiders_come};
use rounds::{ROUNDS, game_beside_a_rock};
use runs::run;

/// Ticks the daemon once a second against `game`, with `mission` (if any) on its stack, and
/// returns the state it saved and the decisions it logged.
async fn watch_game(
    game: &mut LeapGame,
    tag: &str,
    max_ticks: u64,
    mission: Option<&str>,
) -> (ArbiterState, Vec<Value>) {
    watch_game_with(game, tag, max_ticks, mission, None).await
}

async fn watch_game_with(
    game: &mut LeapGame,
    tag: &str,
    max_ticks: u64,
    mission: Option<&str>,
    overlay_path: Option<std::path::PathBuf>,
) -> (ArbiterState, Vec<Value>) {
    let dir = temp_dir(tag);
    if let Some(steps) = mission {
        put_on_stack(&dir, steps);
    }
    let watched = Box::pin(watch_session(game, &dir, max_ticks, overlay_path)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    watched
}

fn put_on_stack(dir: &Path, mission: &str) {
    put_all_on_stack(dir, &[("flight", mission)]);
}

/// Puts missions on the stack by name, the most urgent one first.
fn put_all_on_stack<M: AsRef<str>>(dir: &Path, missions: &[(&str, M)]) {
    let entry = |(priority, (id, mission)): (u32, &(&str, M))| {
        let path = dir.join(format!("{id}.json"));
        std::fs::write(&path, declared(mission.as_ref())).unwrap();
        let (id, path) = (id.to_string(), path.display().to_string());
        crate::stack::StackFileEntry { assignment_id: None, id, priority, path, params: BTreeMap::new() }
    };
    let stack = crate::stack::StackFile { format: 1, missions: (1..).zip(missions).map(entry).collect() };
    crate::stack::save_stack_file(&dir.join("stack.toml"), &stack).unwrap();
}

/// One session of the daemon that keeps its files in `dir`, with all decisions logged there so far. A file `hook` in
/// it names a hook.
async fn watch_session(
    game: &mut LeapGame,
    dir: &Path,
    max_ticks: u64,
    overlay_path: Option<std::path::PathBuf>,
) -> Result<(ArbiterState, Vec<Value>)> {
    let known = overlay_path.as_deref().map(|path| load_overlay_from(path).unwrap());
    Box::pin(watch_session_from(game, dir, max_ticks, overlay_path, known.unwrap_or_default())).await
}

async fn watch_session_from(
    game: &mut LeapGame,
    dir: &Path,
    max_ticks: u64,
    overlay_path: Option<std::path::PathBuf>,
    overlay: LocalOverlay,
) -> Result<(ArbiterState, Vec<Value>)> {
    Box::pin(watch_session_with_detour(game, dir, max_ticks, overlay_path, overlay, None)).await
}

async fn watch_session_with_detour(
    game: &mut LeapGame,
    dir: &Path,
    max_ticks: u64,
    overlay_path: Option<std::path::PathBuf>,
    overlay: LocalOverlay,
    detour_hook: Option<crate::WaypointDetourHook>,
) -> Result<(ArbiterState, Vec<Value>)> {
    let cfg = DaemonConfig {
        stack_file: dir.join("stack.toml"),
        control_file: dir.join("daemon.control.json"),
        status_file: dir.join("daemon.status.json"),
        atlas_path: Some(dir.join("atlas.json")),
        overlay_path,
        duel_policy_path: None,
        shields_path: None,
        auto_update_fetcher: None,
        hooks: std::fs::read_to_string(dir.join("hook")).iter().map(|hook| PluginHook::parse_spec(hook).unwrap()).collect(),
        detour_hook: detour_hook.clone(),
        render_off: !game.drawing.is_empty(),
        tick_interval: Duration::from_secs(1),
        max_ticks,
    };
    let log_path = dir.join("watch.ndjson");
    let sink = crate::telemetry::LogSink::spawn(&log_path, "gmind-daemon").unwrap();
    let signals = Arc::clone(&game.signals);
    game.mock.set_holds_lease(false);
    let heartbeat = LeaseHeartbeat::new();
    let watched = Arc::clone(&heartbeat);
    // Like the task that renews the lease, and gives it up for a silent owner loop.
    let silence = tokio::spawn(async move {
        while watched.is_alive(Duration::from_secs(DEFAULT_DEADMAN_TIMEOUT_S)) {
            tokio::time::sleep(Duration::from_secs(DAEMON_LEASE_RENEW_S)).await;
        }
    });
    let options = RunOptions {
        allow_raw_call: true,
        log: Some(sink.clone()),
        instance_id: std::fs::read_to_string(dir.join("client")).ok(),
        detour_hook,
        ..RunOptions::by(overlay)
    };
    let (looked_dead, ended) = game
        .share(async |link| {
            let mut client = LoggingClient::new(link, sink.clone());
            // Boxed, because the futures of a debug build overflow a small stack.
            let session = Box::pin(run_arbiter_daemon_session(
                &mut client,
                &cfg,
                &options,
                0,
                signals,
                heartbeat,
            ));
            tokio::select! {
                ended = session => (false, ended.map(|_| ())),
                _ = silence => (true, Ok(())),
            }
        })
        .await;
    assert!(!looked_dead, "the owner loop looked dead");
    sink.flush();
    ended.map(|()| {
        let state = ArbiterState::load(&dir.join("daemon_state.json")).unwrap();
        (state, decisions(&log_path))
    })
}

fn operations(log_path: &Path) -> Vec<Value> {
    std::fs::read_to_string(log_path).unwrap().lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .filter(|r| r["kind"] == "operation")
        .collect()
}

#[tokio::test(start_paused = true)]
async fn operational_wait_lifecycle_tracks_multiple_steps_and_new_execution_ids() {
    let dir = tempfile::tempdir().unwrap();
    let (mut game, _) = game_at_rest();
    let path = dir.path().join("watch.ndjson");
    let wait = r#"[{"do":"wait","seconds":2},{"do":"wait","seconds":1}]"#;
    for _ in 0..2 {
        put_on_stack(dir.path(), wait);
        watch_session(&mut game, dir.path(), 7, None).await.unwrap();
        put_all_on_stack::<&str>(dir.path(), &[]);
        watch_session(&mut game, dir.path(), 1, None).await.unwrap();
    }
    let rows = operations(&path);
    let ids: Vec<_> = rows.iter().filter(|r| r["name"] == "mission_accepted").map(|r| &r["mission_execution_id"]).collect();
    assert_eq!(ids.len(), 2);
    assert_ne!(ids[0],ids[1]);
    for id in ids {
        let events: Vec<_> = rows.iter().filter(|r| r["mission_execution_id"] == *id).collect();
        let names: Vec<_> = events.iter().map(|e| e["name"].as_str().unwrap()).collect();
        assert_eq!(names, ["mission_accepted","mission_queued","mission_started",
            "step_entered","step_waiting","wait_entered","wait_exited","step_completed",
            "step_entered","step_waiting","wait_entered","wait_exited","step_completed","mission_completed"]);
        assert_ne!(events[3]["step_id"],events[8]["step_id"]);
        let mission_id = events[3]["mission"].as_str().unwrap();
        assert!(!mission_id.is_empty());
        assert_eq!(events[3]["payload"]["goal_id"], mission_id);
        assert_eq!(events[3]["payload"]["step_index"], 0);
        assert_eq!(events[3]["payload"]["do"], "wait");
        assert_eq!(events[4]["payload"]["goal_id"], mission_id);
        assert_eq!(events[4]["payload"]["step_index"], 0);
        assert_eq!(events[4]["payload"]["do"], "wait");
        assert_eq!(events[4]["payload"]["expected_duration_ms"],2000);
        assert_eq!(events[5]["payload"]["reason"],"planned_rest");
    }
}

fn decisions(log_path: &Path) -> Vec<Value> {
    let log = std::fs::read_to_string(log_path).unwrap();
    let records = log.lines().map(|line| serde_json::from_str::<Value>(line).unwrap());
    records.filter(|record| record["kind"] == "decision").collect()
}

/// The spans in which the daemon was in the mode of an escape, in seconds since the first record.
fn escapes(log: &[Value]) -> Vec<std::ops::Range<f64>> {
    let mut spans: Vec<std::ops::Range<f64>> = Vec::new();
    for mode in log.iter().filter(|record| record["name"] == "mode") {
        let at_s = (mode["ts_ms"].as_f64().unwrap() - log[0]["ts_ms"].as_f64().unwrap()) / 1e3;
        if mode["payload"]["to"] == "Escape" {
            spans.push(at_s..f64::INFINITY);
        } else if let Some(span) = spans.last_mut() {
            span.end = span.end.min(at_s);
        }
    }
    spans
}

/// The goals that a record of this name was written for, and when.
fn told(log: &[Value], name: &str) -> Vec<(String, f64)> {
    let since_start_s = |record: &Value| (record["ts_ms"].as_f64().unwrap() - log[0]["ts_ms"].as_f64().unwrap()) / 1e3;
    let records = log.iter().filter(|record| record["name"] == name);
    records.map(|r| (r["payload"]["goal_id"].as_str().unwrap().to_owned(), since_start_s(r))).collect()
}

fn named(log: &[Value], name: &str) -> Vec<Value> {
    log.iter().filter(|r| r["name"] == name).map(|r| r["payload"].clone()).collect()
}

/// A ship at rest in the shade of a rock, and a point 1.5 km further into that shade.
fn game_at_rest() -> (LeapGame, Vec3) {
    let mut game = LeapGame::new([501_505.0, 0.0, 0.0], [600_000.0, 0.0, 0.0], 0.0);
    game.rock = Some(([500_000.0, 0.0, 0.0], 325.0));
    (game, [503_005.0, 0.0, 0.0])
}

/// A flight from there that has the ship for some `seconds`, since it spares the charge that a Leap takes.
fn flight_for(seconds: f64) -> Value {
    json!({"do": "flight", "to": "point", "point": [501_505.0 + 77.7 * (seconds - 7.0), 0.0, 0.0], "economy": 1.0})
}

/// A ship at rest in sunlight that does not heat it too much.
fn game_in_sunlight(cruise_mps: f64) -> LeapGame {
    let (mut game, _) = game_at_rest();
    game.rock = Some(([500_000.0, 0.0, 60_000.0], 325.0));
    (game.sunny_k, game.cruise_mps) = (300.0, cruise_mps);
    game
}

/// Leaves so little fuel in the bays that the daemon refuels at once from the hold.
fn run_low_on_fuel(game: &mut LeapGame) {
    (game.fuel_kg, game.hold_kg) = (100.0, 100.0);
}

/// Runs the daemon with `steps` put on its stack after 10 s.
async fn watch_mission_at_10_s(game: &mut LeapGame, tag: &str, steps: Value) -> Vec<Value> {
    let dir = temp_dir(tag);
    let stack = dir.clone();
    game.then = Some((10.0, Box::new(move || put_on_stack(&stack, &steps.to_string()))));
    let (_, log) = Box::pin(watch_session(game, &dir, 90, None)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    log
}

#[tokio::test]
async fn reconcile_duel_policy_replaces_active_policy_on_hot_reload() {
    let dir = temp_dir("duel_policy_hot_reload");
    let overlay_path = dir.join("overlay.toml");
    std::fs::write(&overlay_path, "").unwrap();
    let cfg = DaemonConfig {
        stack_file: dir.join("stack.toml"),
        control_file: dir.join("daemon.control.json"),
        status_file: dir.join("daemon.status.json"),
        atlas_path: Some(dir.join("atlas.json")),
        overlay_path: Some(overlay_path),
        duel_policy_path: None,
        shields_path: None,
        auto_update_fetcher: None,
        hooks: Vec::new(),
        detour_hook: None,
        render_off: false,
        tick_interval: Duration::from_secs(1),
        max_ticks: 1,
    };
    let mut client = MockClient::new();
    let opts = RunOptions::default();
    let stack = StackWatch::new(cfg.stack_file.clone());
    let mut session = Session::begin(
        &mut client,
        Some(&cfg),
        stack,
        &opts,
        0,
        EventSignals::new(),
        LeaseHeartbeat::new(),
    )
    .await;

    // 1. Legacy (unlabeled) policy hot-reload replaces v1 with v2.
    let v1: Arc<DuelPolicy> = Arc::new(serde_json::from_value(json!({ "schema": "ghost.duel_policy.v1", "us_hull_hp": 2000.0 })).unwrap());
    let v2: Arc<DuelPolicy> = Arc::new(serde_json::from_value(json!({ "schema": "ghost.duel_policy.v1", "us_hull_hp": 2500.0 })).unwrap());
    session.loaded_duel_policy = Some(Arc::clone(&v1));
    session.reconcile_duel_policy();
    assert!(Arc::ptr_eq(session.limits.duel_policy.as_ref().unwrap(), &v1));
    session.loaded_duel_policy = Some(Arc::clone(&v2));
    session.reconcile_duel_policy();
    assert!(Arc::ptr_eq(session.limits.duel_policy.as_ref().unwrap(), &v2));

    // 2. Identity-labeled policy hot-reload replaces v1 with v2 when live ship/modules match.
    session.polls.set_test_ship_fit(
        100_001,
        json!({ "modules": [{ "type_name": "Railgun" }, { "type_name": "Generator" }] }),
    );
    let id_v1: Arc<DuelPolicy> = Arc::new(
        serde_json::from_value(json!({
            "schema": "ghost.duel_policy.v1",
            "us_hull_hp": 2000.0,
            "us_ship_item_id": 100_001,
            "us_fit_modules": ["Generator", "Railgun"]
        }))
        .unwrap(),
    );
    let id_v2: Arc<DuelPolicy> = Arc::new(
        serde_json::from_value(json!({
            "schema": "ghost.duel_policy.v1",
            "us_hull_hp": 2200.0,
            "us_ship_item_id": 100_001,
            "us_fit_modules": ["Generator", "Railgun"]
        }))
        .unwrap(),
    );
    session.loaded_duel_policy = Some(Arc::clone(&id_v1));
    session.reconcile_duel_policy();
    assert!(Arc::ptr_eq(session.limits.duel_policy.as_ref().unwrap(), &id_v1));
    session.loaded_duel_policy = Some(Arc::clone(&id_v2));
    session.reconcile_duel_policy();
    assert!(Arc::ptr_eq(session.limits.duel_policy.as_ref().unwrap(), &id_v2));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn grid_look_emits_periodically_on_player_enter_leave_and_scan_changes() {
    let mut tracker = GridLookTracker::default();
    let t0 = Instant::now();
    let base_snap = |pos: Option<Vec3>, sys: u64, players: Vec<NearbyShipSummary>| {
        let mut snap = crate::safety::snapshot_from_values(
            &json!({"in_space": pos.is_some(), "solar_system_id": sys, "ball_id": "b1", "position": pos}),
            &json!({"external": 2.7, "internal": 40.0, "overheat_at": 500.0}),
            &json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 2_000.0, "hull_damage": 0.0}),
            &json!({"ships": []}),
            &SafetyLimits::default(),
        );
        snap.all_players = players;
        snap
    };
    let pilot = |ball: &str, pid: u64, hull: &str, dist: f64, speed: f64| {
        NearbyShipSummary::read(&json!({
            "ball_id": ball,
            "pilot_id": pid,
            "type_name": hull,
            "npc": false,
            "distance": dist,
            "speed": speed
        }))
    };

    // Out of space or missing position emits nothing.
    assert!(tracker.maybe_record(&base_snap(None, SYS_A, vec![]), Some(1), t0).is_none());

    // First valid look emits immediately even when empty.
    let first = tracker.maybe_record(&base_snap(Some([10.0, 20.0, 30.0]), SYS_A, vec![]), Some(1), t0).unwrap();
    assert_eq!(first["system"], SYS_A);
    assert_eq!(first["x"], 10.0);
    assert_eq!(first["scanned"], false);
    assert_eq!(first["ships"].as_array().unwrap().len(), 0);

    // Within 60 s with unchanged empty view emits nothing.
    assert!(
        tracker
            .maybe_record(&base_snap(Some([10.0, 20.0, 30.0]), SYS_A, vec![]), Some(1), t0 + Duration::from_secs(30))
            .is_none()
    );

    // At 60 s emits periodic empty look.
    let periodic = tracker
        .maybe_record(&base_snap(Some([10.0, 20.0, 30.0]), SYS_A, vec![]), Some(1), t0 + Duration::from_secs(60))
        .unwrap();
    assert_eq!(periodic["ships"].as_array().unwrap().len(), 0);

    // Player enters: emits immediately, skipping NPCs, empty hulls, and self, and deduplicating across lists.
    let mut snap_enter = base_snap(
        Some([10.0, 20.0, 30.0]),
        SYS_A,
        vec![
            pilot("b2", 200, "USV", 12_000.0, 150.0),
            NearbyShipSummary::read(&json!({"ball_id": "b3", "pilot_id": 300, "npc": true, "distance": 5_000.0})),
            NearbyShipSummary::read(&json!({"ball_id": "b4", "pilot_id": null, "npc": false, "distance": 5_000.0})),
            pilot("b1", 1, "SelfShip", 0.0, 0.0),
        ],
    );
    snap_enter.aggressors.push(pilot("b2", 200, "USV", 12_000.0, 150.0));
    snap_enter.friends.push(pilot("b5", 500, "Reflex", 5_000.0, 80.0));
    let enter = tracker.maybe_record(&snap_enter, Some(1), t0 + Duration::from_secs(65)).unwrap();
    let ships = enter["ships"].as_array().unwrap();
    assert_eq!(ships.len(), 2);
    assert_eq!(ships[0]["pilot_id"], 500);
    assert_eq!(ships[0]["ship"], "Reflex");
    assert_eq!(ships[1]["pilot_id"], 200);
    assert_eq!(ships[1]["ship"], "USV");

    // Scan finishes at current spot -> emits immediately with scanned = true.
    tracker.note_scan(SYS_A, Some([10.0, 20.0, 30.0]));
    let scanned = tracker.maybe_record(&snap_enter, Some(1), t0 + Duration::from_secs(68)).unwrap();
    assert_eq!(scanned["scanned"], true);

    // Player leaves -> emits immediately with ships = [] and still scanned within 50 km.
    let leave = tracker
        .maybe_record(&base_snap(Some([1_000.0, 20.0, 30.0]), SYS_A, vec![]), Some(1), t0 + Duration::from_secs(70))
        .unwrap();
    assert_eq!(leave["ships"].as_array().unwrap().len(), 0);
    assert_eq!(leave["scanned"], true);

    // Moving > 50 km clears scanned on the next emission.
    let moved = tracker
        .maybe_record(&base_snap(Some([100_000.0, 20.0, 30.0]), SYS_A, vec![]), Some(1), t0 + Duration::from_secs(135))
        .unwrap();
    assert_eq!(moved["scanned"], false);

    // Changing solar system emits immediately even within 60 s and clears scanned.
    tracker.note_scan(SYS_A, Some([100_000.0, 20.0, 30.0]));
    let jumped = tracker
        .maybe_record(&base_snap(Some([0.0, 0.0, 0.0]), SYS_B, vec![]), Some(1), t0 + Duration::from_secs(140))
        .unwrap();
    assert_eq!(jumped["system"], SYS_B);
    assert_eq!(jumped["scanned"], false);
}

#[test]
fn opportunity_tracker_raises_unshielded_good_odds_targets_and_deduplicates() {
    use crate::duel::DuelPolicy;
    use crate::shields::{ShieldState, TargetShieldReading};

    let now = Instant::now();
    let now_s = crate::daemon::now_ms() / 1_000;
    let until_s = now_s + 3_600;
    let raw_policy = json!({
        "schema": "ghost.duel_policy.v1",
        "valid_until_utc": format!("unix:{until_s}"),
        "strategies": { "kite": ["otherwise: keep 35 km, circle"] },
        "openings": {
            "HullA": {
                "pilot": "PilotA",
                "opens": [
                    {
                        "max_range_m": 60_000.0,
                        "ways": [
                            { "way": "kite", "kills": [1.0, 0.98, 0.95], "dies": [0.0, 0.0, 0.0], "retreat_hp_frac": 0.40 }
                        ]
                    }
                ]
            }
        }
    });
    let policy = DuelPolicy::from_json_str(&raw_policy.to_string()).unwrap();
    let mut overlay = LocalOverlay { never_attack: Some(vec![700]), ..LocalOverlay::default() };
    let limits = SafetyLimits { self_character_id: Some(1), ..SafetyLimits::default() };

    let mk_player = |ball: &str, pid: u64, name: &str, ship_name: &str, shield: Option<ShieldState>| {
        let mut s = NearbyShipSummary::read(&json!({
            "ball_id": ball,
            "pilot_id": pid,
            "pilot_name": name,
            "name": ship_name,
            "npc": false,
            "distance": 24_000.0,
            "speed": 2.0
        }));
        s.target_shield = shield.map(|state| TargetShieldReading {
            state,
            power_left_s: Some(300.0),
            age_s: Some(1.0),
            read_ms: Some(now_s * 1_000),
            power_until_ms: Some((now_s + 300) * 1_000),
        });
        s
    };
    let mk_snap = |players: Vec<NearbyShipSummary>| {
        let mut snap = crate::safety::snapshot_from_values(
            &json!({"in_space": true, "solar_system_id": 30_000_001, "ball_id": "self-ball", "position": [0.0, 0.0, 0.0]}),
            &json!({"internal": 290.0, "external": 100.0, "overheat_at": 500.0}),
            &json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
            &json!({"hull_hp": 1000.0, "hull_damage": 0.0}),
            &json!({"ships": []}),
            &limits,
        );
        snap.all_players = players;
        snap
    };

    let mut tracker = OpportunityTracker::default();
    let now_ms = now_s * 1_000;

    // 1. Shielded target is skipped.
    let shielded = mk_snap(vec![mk_player("b1", 500, "PilotA", "HullA", Some(ShieldState::Raised))]);
    assert!(tracker.observe(&shielded, &limits, Some(&policy), &overlay, None, false, now_ms, now).is_empty());

    // 2. Unshielded qualifying target emits once and deduplicates on the next tick.
    let unshielded = mk_snap(vec![mk_player("b1", 500, "PilotA", "HullA", Some(ShieldState::Lowered))]);
    let first = tracker.observe(&unshielded, &limits, Some(&policy), &overlay, None, false, now_ms, now);
    assert_eq!(first.len(), 1);
    assert_eq!(first[0].0["pilot_id"], 500);
    assert_eq!(first[0].0["other_players"], 0);
    assert!(first[0].1.contains("target opportunity: PilotA (500)"));
    assert!(
        tracker
            .observe(&unshielded, &limits, Some(&policy), &overlay, None, false, now_ms, now + Duration::from_secs(5))
            .is_empty()
    );

    // 3. Target leaves and returns -> emits again immediately.
    let empty = mk_snap(vec![]);
    assert!(tracker.observe(&empty, &limits, Some(&policy), &overlay, None, false, now_ms, now + Duration::from_secs(10)).is_empty());
    let returned = tracker.observe(&unshielded, &limits, Some(&policy), &overlay, None, false, now_ms, now + Duration::from_secs(12));
    assert_eq!(returned.len(), 1);

    // 4. Already drilling active_pilot, never_attack, or stronger ship in view suppresses emission.
    tracker.clear();
    assert!(tracker.observe(&unshielded, &limits, Some(&policy), &overlay, Some(500), false, now_ms, now).is_empty());
    let protected = mk_snap(vec![mk_player("b2", 700, "PilotA", "HullA", Some(ShieldState::Lowered))]);
    assert!(tracker.observe(&protected, &limits, Some(&policy), &overlay, None, false, now_ms, now).is_empty());
    let mut with_stronger = unshielded.clone();
    with_stronger.stronger.push(crate::group_fire::Stronger {
        ball_id: "b9".into(),
        name: "BigShip".into(),
        distance_m: 30_000.0,
        loss: 0.90,
    });
    assert!(tracker.observe(&with_stronger, &limits, Some(&policy), &overlay, None, false, now_ms, now).is_empty());

    // 5. Avoid system suppresses emission.
    overlay.avoid_systems.push(30_000_001);
    assert!(tracker.observe(&unshielded, &limits, Some(&policy), &overlay, None, false, now_ms, now).is_empty());
}

#[test]
fn nest_module_id_prefers_online_nest_and_skips_unrelated_modules() {
    let none = json!({"modules": [
        {"module_id": 10, "type_name": "Nursery", "online": true},
        {"module_id": 11, "type_name": "Handling Room", "online": true}
    ]});
    assert_eq!(nest_module_id(&none), None);

    let offline_only = json!({"modules": [
        {"module_id": 20, "type_name": "Nest", "online": false}
    ]});
    assert_eq!(nest_module_id(&offline_only), Some(json!(20)));

    let both = json!({"modules": [
        {"module_id": 20, "type_name": "Nest", "online": false},
        {"module_id": 21, "type_name": "Nest", "online": true}
    ]});
    assert_eq!(nest_module_id(&both), Some(json!(21)));
}

#[test]
fn step_mismatch_tracker_alerts_once_per_parked_episode_and_checks_mining_beam() {
    let make_goal = |id: &str, step: Value| ActiveGoal {
        id: id.into(),
        priority: 2,
        goal: GoalKind::Sequence {
            steps: vec![GoalKind::DelegatedStep {
                step: Box::new(serde_json::from_value::<Step>(step).unwrap()),
                completed: false,
                next: None,
                progress: Value::Null,
                in_flight: false,
                recovered_in_flight: false,
            }],
            cursor: 0,
        },
        background: false,
        parked_ok: std::collections::BTreeMap::new(),
        avoid_zones: Vec::new(),
        allowed_scopes: Vec::new(),
        when_attacked: None,
        max_death_chance: None,
        raider_outlook_s: None, loot_kills: None, max_gear_loss_chance: None,
        requires: crate::mission::Requirements::default(),
        execution_id: None,
        assignment_id: None,
        mission_sha256: None,
        script_id: None,
        order_id: None,
        override_escape: false,
        shield_on_failure: false,
        fuel_reserve_kg: None,
        return_casts: None,
        max_shell_injuries: None,
        on_stranger: None,
        on_escape: None,
        check_in_every_s: None,
        stuck_after_check_ins: None,
        switch_wait_s: None,
        max_online_leaps: None,
        pending_switch: None,
        allow_attack_player: false,
        cancelling: false,
        was_home: false,
        last_can_ball_id: None,
        merged_section_ids: Vec::new(),
        delivered_section_id: None,
    };

    let travel_goal = make_goal(
        "trip-1",
        json!({"do": "flight", "to": "point", "point": [100_000.0, 0.0, 0.0]}),
    );
    let mods_with_thruster = json!({"modules": [
        {"module_id": 1, "type_name": "Thruster", "group_name": "Propulsion", "online": true}
    ]});
    let mods_no_thruster = json!({"modules": [
        {"module_id": 1, "type_name": "Thruster", "group_name": "Propulsion", "online": false}
    ]});

    let mut tracker = StepMismatchTracker::default();
    let t0 = Instant::now();

    // Below threshold (20 s): silent.
    assert!(tracker
        .observe(&travel_goal, true, 0.0, Some(45.0), false, false, true, false, Some(true), false, None, Some(&mods_with_thruster), None, t0)
        .is_none());
    assert!(tracker
        .observe(&travel_goal, true, 0.0, Some(45.0), false, false, true, false, Some(true), false, None, Some(&mods_with_thruster), None, t0 + Duration::from_secs(20))
        .is_none());

    // At 25 s with shield up: emits once with expected="moving", seen="parked", reason="shield up".
    let hit = tracker
        .observe(&travel_goal, true, 0.0, Some(45.0), false, false, true, false, Some(true), false, None, Some(&mods_with_thruster), Some("held_still"), t0 + Duration::from_secs(25))
        .expect("should emit step_mismatch at 25 s");
    assert_eq!(hit["goal_id"], "trip-1");
    assert_eq!(hit["step"], 0);
    assert_eq!(hit["do"], "flight");
    assert_eq!(hit["expected"], "moving");
    assert_eq!(hit["seen"], "parked");
    assert_eq!(hit["for_s"], 25.0);
    assert_eq!(hit["reason"], "shield up");
    assert_eq!(hit["last_error"], "held_still");

    // Still parked at 40 s: does NOT re-emit while state stays bad.
    assert!(tracker
        .observe(&travel_goal, true, 0.0, Some(45.0), false, false, true, false, Some(true), false, None, Some(&mods_with_thruster), None, t0 + Duration::from_secs(40))
        .is_none());

    // Moves (>= 1.0 m/s): clears the mismatch episode.
    assert!(tracker
        .observe(&travel_goal, true, 40.0, Some(45.0), false, false, false, false, Some(true), false, None, Some(&mods_with_thruster), None, t0 + Duration::from_secs(45))
        .is_none());

    // Valid wait (e.g. Escape / cast / cooling): never triggers even across 60 s.
    assert!(tracker
        .observe(&travel_goal, true, 0.0, Some(45.0), false, false, false, false, Some(true), true, None, Some(&mods_with_thruster), None, t0 + Duration::from_secs(50))
        .is_none());
    assert!(tracker
        .observe(&travel_goal, true, 0.0, Some(45.0), false, false, false, false, Some(true), true, None, Some(&mods_with_thruster), None, t0 + Duration::from_secs(110))
        .is_none());

    // Parks again with thruster offline -> emits a fresh alert with reason "no thruster online".
    assert!(tracker
        .observe(&travel_goal, true, 0.0, Some(0.0), false, false, false, false, Some(true), false, None, Some(&mods_no_thruster), None, t0 + Duration::from_secs(120))
        .is_none());
    let hit2 = tracker
        .observe(&travel_goal, true, 0.0, Some(0.0), false, false, false, false, Some(true), false, None, Some(&mods_no_thruster), None, t0 + Duration::from_secs(146))
        .expect("should re-emit after moving in between");
    assert_eq!(hit2["reason"], "no thruster online");

    // creche_exit before stage "leave" is silent; at stage "leave" it monitors movement.
    let creche_goal = make_goal("exit-1", json!({"do": "creche_exit"}));
    assert!(tracker
        .observe(&creche_goal, true, 0.0, Some(45.0), false, false, false, false, Some(true), false, Some("outfit"), Some(&mods_with_thruster), None, t0 + Duration::from_secs(200))
        .is_none());
    assert!(tracker
        .observe(&creche_goal, true, 0.0, Some(45.0), false, false, false, false, Some(true), false, Some("outfit"), Some(&mods_with_thruster), None, t0 + Duration::from_secs(260))
        .is_none());

    // Harvest without online mining beam alerts immediately once, resets when beam comes online.
    let harvest_goal = make_goal(
        "mine-1",
        json!({"do": "harvest", "kind": "Spar", "max_cuts": 1}),
    );
    let mods_with_beam = json!({"modules": [
        {"module_id": 2, "type_name": "Cutting Laser", "group_name": "Mining", "online": true}
    ]});
    let beam_hit = tracker
        .observe(&harvest_goal, true, 0.0, Some(45.0), false, false, false, false, Some(true), false, None, Some(&mods_with_thruster), None, t0 + Duration::from_secs(300))
        .expect("harvest without mining beam should emit step_mismatch");
    assert_eq!(beam_hit["expected"], "beam_online");
    assert_eq!(beam_hit["seen"], "no_beam_online");
    assert_eq!(beam_hit["reason"], "no mining beam online");
    // Does not repeat while beam stays absent.
    assert!(tracker
        .observe(&harvest_goal, true, 0.0, Some(45.0), false, false, false, false, Some(true), false, None, Some(&mods_with_thruster), None, t0 + Duration::from_secs(305))
        .is_none());
    // Beam comes online -> clears; goes offline again -> emits again.
    assert!(tracker
        .observe(&harvest_goal, true, 0.0, Some(45.0), false, false, false, false, Some(true), false, None, Some(&mods_with_beam), None, t0 + Duration::from_secs(310))
        .is_none());
    assert!(tracker
        .observe(&harvest_goal, true, 0.0, Some(45.0), false, false, false, false, Some(true), false, None, Some(&mods_with_thruster), None, t0 + Duration::from_secs(315))
        .is_some());

    // Live-shaped get_temperature ("external", not "external_k") suppresses step_mismatch during
    // a flight to shade in observe_beside, and planned waits / cast_waiting (> 30 s) suppress it during travel.
    let dir = tempfile::tempdir().unwrap();
    let sink = crate::telemetry::LogSink::spawn(dir.path().join("watch.ndjson"), "test").unwrap();
    let now_ms = crate::daemon::now_ms();
    sink.write_poll(
        "get_ship_state",
        &json!({}),
        &Ok(json!({"in_space": true, "speed": 0.0, "max_speed": 45.0})),
        Duration::from_millis(5),
    );
    sink.write_poll(
        "get_temperature",
        &json!({}),
        &Ok(json!({"external": 66.7, "internal": 72.1, "overheat_at": 500.0})),
        Duration::from_millis(5),
    );
    let shade_goal = make_goal("shade-1", json!({"do": "flight", "to": "shade"}));
    let mut beside_tracker = StepMismatchTracker::default();
    let fw_shaded = sink.flight_watch();
    assert_eq!(fw_shaded.external_k, Some(66.7));
    assert!(beside_tracker
        .observe_beside(&shade_goal, &fw_shaded, now_ms, 250.0, false, false, false, Some(&mods_with_thruster), None, t0)
        .is_none());
    assert!(beside_tracker
        .observe_beside(&shade_goal, &fw_shaded, now_ms, 250.0, false, false, false, Some(&mods_with_thruster), None, t0 + Duration::from_secs(40))
        .is_none());

    // Planned wait guard (e.g. cooling stop or Interval::new(Wait::Cooldown)) suppresses step_mismatch across 40 s.
    let _cooldown = crate::telemetry::Interval::new(
        &sink,
        crate::telemetry::Wait::Cooldown,
        json!({"expected_duration_ms": 45_000}),
    );
    let fw_wait = sink.flight_watch();
    assert!(fw_wait.planned_wait_active);
    assert!(beside_tracker
        .observe_beside(&travel_goal, &fw_wait, now_ms, 250.0, false, false, false, Some(&mods_with_thruster), None, t0 + Duration::from_secs(50))
        .is_none());
    assert!(beside_tracker
        .observe_beside(&travel_goal, &fw_wait, now_ms, 250.0, false, false, false, Some(&mods_with_thruster), None, t0 + Duration::from_secs(90))
        .is_none());
    drop(_cooldown);
    assert!(!sink.flight_watch().planned_wait_active);

    // cast_waiting with wait_s: 45 extends cast_busy_until_ms past 45 s (to 60 s).
    sink.write("decision", "cast_waiting", json!({"label": "gate", "reason": "cooldown", "wait_s": 45.0}));
    let fw_cast = sink.flight_watch();
    assert!(
        fw_cast.cast_busy_until_ms >= now_ms + 55_000,
        "cast_waiting(wait_s=45) should cover full cooldown + margin: {}",
        fw_cast.cast_busy_until_ms.saturating_sub(now_ms)
    );
}

#[test]
fn goal_starts_multi_batch_craft_chain_matches_only_batch_one_of_chains() {
    let make = |id: &str, json_step: &str| {
        let steps = parse_mission_str(&format!("[{json_step}]")).unwrap();
        mission_to_active_goal(id, 2, "sha", &steps).unwrap()
    };

    // 1. Multi-batch refine (60 runs > 25 cap) on batch 1 -> true.
    let mut chain = make("chain", r#"{"do": "craft", "module": "Emergency Processor", "recipe_id": 12, "runs": 60}"#);
    assert!(goal_starts_multi_batch_craft_chain(&[chain.clone()], "chain"));

    // 2. Once batch 1 has started or made runs (batches 2..N) -> false (never between batches).
    match &mut chain.goal {
        GoalKind::CraftOrder { runs_made, .. } => *runs_made = 25,
        GoalKind::Sequence { steps, .. } => {
            if let GoalKind::CraftOrder { runs_made, .. } = &mut steps[0] {
                *runs_made = 25;
            }
        }
        other => panic!("unexpected goal kind: {other:?}"),
    }
    assert!(!goal_starts_multi_batch_craft_chain(&[chain], "chain"));

    // 3. Single-batch craft (5 runs <= 25 cap) -> false.
    let small = make("small", r#"{"do": "craft", "module": "Emergency Printer", "recipe_id": 69, "runs": 5}"#);
    assert!(!goal_starts_multi_batch_craft_chain(&[small], "small"));

    // 4. Fire-and-leave craft (single job left running) -> false.
    let leave = make("leave", r#"{"do": "craft", "module": "Small Assembler", "recipe_id": 12, "runs": 60, "leave": true}"#);
    assert!(!goal_starts_multi_batch_craft_chain(&[leave], "leave"));
}
