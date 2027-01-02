//! Simulated end-to-end tests for Python scripts (`monty` 1.7.0) running beside the daemon.
//!
//! Covers all required behaviors from the mission-language switch:
//! - daemon killed or swapped during an order and between two orders (no step flies twice)
//! - interpreter dies by endless loop, recursion, and memory exhaustion (guard keeps running)
//! - 1-hour `sleep(3600)` keeps claim alive and trips no limit
//! - claim lapses after 5 minutes of silence; reclaims if nobody else flew, ends (`claim_lost`) if someone did
//! - `go_home` at home ends at once as `done` with 0 casts/flights
//! - two scripts contending for one ship (`ship_claimed`, `--next`, `--replace`)
//! - background `craft` / machine-only work runs beside a claimed flight without needing a claim
//! - owner takeover (`stop` or foreground stack mission) evicts active script (`owner_stopped`)
//! - simulated comms link drop mid-order reconnects and polls the same `order_id` (no double fly)
//! - attacking a player without `--allow attack-player` is refused (`missing_right`)
//! - existing JSON step lists & `requires`, harvest zero-gain (`nothing_to_harvest`), fuel-home
//!   advisory, unknown step/field rejection, repeating `wreck_round`, and `REASON_CODES` coverage.

use super::*;
use crate::script::{
    FlyOptions, HeartbeatStatus, LocalDaemonTransport, ScriptRunConfig, ScriptTransport,
    load_script_or_json, run_script,
};
use crate::script_ipc::{
    CLAIM_LAPSE_MS, ClaimMode, OrderOutcome, OrderState, REASON_CODES, ScriptIpcPaths,
    ScriptRequest, ScriptResponse, classify_reason,
};
use crate::step::Right;
use std::sync::atomic::{AtomicUsize, Ordering};
use tokio::sync::oneshot;

fn routine_rights() -> Vec<Right> {
    Right::ALL
        .iter()
        .copied()
        .filter(|r| *r != Right::AttackPlayer)
        .collect()
}

fn fast_transport(
    ipc: ScriptIpcPaths,
    script_id: &str,
    mode: ClaimMode,
    rights: Vec<Right>,
) -> LocalDaemonTransport {
    let mut t = LocalDaemonTransport::new(ipc, script_id.to_owned(), mode, rights);
    t.poll_interval = Duration::from_millis(50);
    t.ipc_timeout = Duration::from_secs(30);
    t
}

/// Runs the real production `Session::run()` loop (`drive` + `under_way` + `script_ipc`) until
/// `stop_rx` fires, then saves and returns `ArbiterState`.
async fn run_daemon_until(
    game: &mut LeapGame,
    config: &DaemonConfig,
    overlay: &LocalOverlay,
    stop_rx: oneshot::Receiver<()>,
) -> ArbiterState {
    let mut session = begin(game, config, overlay).await;
    tokio::select! {
        _ = session.run() => {}
        _ = stop_rx => {}
    }
    session.state.save().unwrap();
    session.state
}

#[test]
fn reason_codes_classification_covers_every_canonical_code() {
    let samples = [
        ("harvest of \"Spar\" yielded nothing aboard after 2 cut(s)", "nothing_to_harvest"),
        ("no hold has room for another unit of ore", "hold_full"),
        ("Nothing in reach fits Pyroxenite", "missing_materials"),
        ("bingo fuel reserve exceeded", "low_fuel"),
        ("Cutting Laser has no loaded lens and no spare lens in cargo", "no_lens"),
        ("guided flight stalled in 5 detours", "way_blocked"),
        ("the target is gone", "target_gone"),
        ("estimated chance of dying 90%", "in_danger"),
        ("external temperature too hot", "too_hot"),
        ("NotEnoughEnergy in capacitor", "low_capacitor"),
        ("ship is docked; undock first", "docked"),
        ("no interior fit spot available for \"Displacement Shield\"", "no_fit_spot"),
        ("no exterior fit spot available for \"Cast Torch\"", "no_fit_spot"),
        ("no \"Displacement Shield\" found in cargo", "target_gone"),
        ("no \"Capacitor Bank\" found in cargo", "target_gone"),
        ("the shield stays up", "shield_up"),
        ("cannot move while shielded", "shield_up"),
        ("ship_lost: respawn phase choosing_location", "ship_lost"),
        ("ship destroyed in sunlight", "ship_lost"),
        ("action on cooldown", "cooldown"),
        ("request timed out waiting for reply", "timeout"),
        ("wrong_system: cast belongs to system \"SYS-B\", but ship is in system 30000001", "wrong_system"),
        ("gate_to \"SYS-A\" is the current solar system", "wrong_system"),
        ("cast would stay inside the current system", "stayed_in_system"),
        ("laid_cast chance 68% is below min_chance 70%", "cast_chance_too_low"),
        ("cast missed: the ship came down elsewhere", "cast_missed"),
        ("other players are too close to it: estimated chance of dying 25%", "players_too_close"),
        ("The stacks picked cover not even one run: Metal (3 of 247 units a run: short)", "missing_materials"),
        ("min_chance below 95% requires 3 spare cast torches aboard", "missing_materials"),
        ("craft output too large for any cargo container: finished job requires 384.0 m3", "hold_full"),
        ("game_error (-32000): ShipCargoOverloaded2", "hold_full"),
        ("cast quote refused for point: Refuel { need_kg: 120.0, held_kg: 40.0 }", "low_fuel"),
        ("ship is short of fuel for return cast", "low_fuel"),
        ("missing required module Emergency Printer", "missing_requirement"),
        ("attacking a player requires --allow attack-player", "missing_right"),
        ("30.0 km from local avoid zone \"Den\"", "avoid_zone"),
        ("unknown step `bogus`", "invalid_step"),
        ("another script holds the ship", "ship_claimed"),
        ("script claim has lapsed", "claim_lost"),
        ("stopped by owner", "owner_stopped"),
        ("order cancelled by script", "cancelled"),
        ("stuck: not moving or casting", "stuck"),
        ("order_unknown: daemon has never seen this order_id", "order_unknown"),
        ("order_pruned: outcome was pruned", "order_pruned"),
        ("outcome_unknown: daemon restarted while non-idempotent step was in flight", "outcome_unknown"),
        ("game_error (-32000): invalid target", "game_refused"),
        ("unexpected internal glitch", "execution_error"),
    ];
    for (msg, expected) in samples {
        assert!(
            REASON_CODES.contains(&expected),
            "{expected} must be listed in REASON_CODES"
        );
        assert_eq!(
            classify_reason(msg),
            expected,
            "classify_reason({msg:?}) mismatch"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn daemon_killed_during_order_and_between_two_orders_continues_without_double_flying() {
    let (dir, config) = in_folder("script_daemon_restart");
    let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
    let overlay = LocalOverlay::default();
    let here = [0.0, 0.0, 0.0];
    let p1 = [800.0, 0.0, 0.0];
    let p2 = [1_600.0, 0.0, 0.0];
    let mut game = LeapGame::new(here, p2, 40.0);

    let source = format!(
        r#"
r1 = fly(flight(to="point", point=[{}, 0.0, 0.0]), wait(seconds=1, reason="hold_in_shade", until="timer_elapsed"))
assert r1.done, f"first order failed: {{r1.reason}} {{r1.text}}"
r2 = fly(flight(to="point", point=[{}, 0.0, 0.0]))
assert r2.done, f"second order failed: {{r2.reason}} {{r2.text}}"
"#,
        p1[0], p2[0]
    );
    let cfg = ScriptRunConfig {
        script_id: "restart-script".into(),
        heartbeat_interval: Duration::from_secs(15),
        ..Default::default()
    };
    let mut transport = fast_transport(ipc.clone(), &cfg.script_id, ClaimMode::Normal, routine_rights());

    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let daemon_task = async {
        // Phase 1: run 2 seconds into order 1, then simulate a true hard kill (drop Session
        // WITHOUT calling state.save(); next daemon loads only what the daemon persisted itself).
        {
            let mut s1 = begin(&mut game, &config, &overlay).await;
            tokio::select! {
                _ = s1.run() => {}
                _ = tokio::time::sleep(Duration::from_secs(2)) => {}
            }
        }
        // Phase 2: fresh daemon loads daemon_state.json, finishes order 1, then hard-kills
        // between order 1 & order 2 WITHOUT calling state.save().
        {
            let mut s2 = begin(&mut game, &config, &overlay).await;
            tokio::select! {
                _ = s2.run() => {}
                _ = async {
                    loop {
                        tokio::time::sleep(Duration::from_millis(200)).await;
                        if let Ok(saved) = ArbiterState::load(&config.status_file.with_file_name("daemon_state.json"))
                            && saved.order_outcomes.contains_key("restart-script:1")
                        {
                            break;
                        }
                    }
                } => {}
            }
        }
        // Phase 3: third daemon instance picks up order 2 with the persisted claim.
        run_daemon_until(&mut game, &config, &overlay, stop_rx).await
    };

    let script_task = async {
        let rep = run_script(&source, &cfg, &mut transport).await.unwrap();
        let _ = stop_tx.send(());
        rep
    };

    let (final_state, report) = tokio::join!(daemon_task, script_task);
    assert!(report.completed, "script should complete across daemon restarts: {report:?}");
    assert_eq!(report.orders_sent, 2);
    assert!(report.outcomes.iter().all(|o| o.state == OrderState::Done), "{report:?}");
    let stored = final_state.order_outcomes.get("restart-script:1").unwrap();
    assert_eq!(stored.state, OrderState::Done);
    assert!(
        norm(sub(game.position, p2)) < 250.0,
        "ship should end near p2, got {:?}",
        game.position
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn interpreter_endless_loop_and_recursion_die_cleanly_while_daemon_finishes_active_order() {
    let (dir, config) = in_folder("script_limits");
    let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
    let overlay = LocalOverlay::default();
    let mut game = LeapGame::new([0.0, 0.0, 0.0], [800.0, 0.0, 0.0], 40.0);

    // 1. Endless loop trips max_turn_duration cleanly without touching the daemon.
    let cfg_loop = ScriptRunConfig {
        max_turn_duration: Duration::from_millis(80),
        ..Default::default()
    };
    let mut t_loop = fast_transport(ipc.clone(), "loop-script", ClaimMode::Normal, routine_rights());
    let rep_loop = run_script("while True:\n    pass\n", &cfg_loop, &mut t_loop)
        .await
        .unwrap();
    assert!(!rep_loop.completed, "endless loop must not complete: {rep_loop:?}");
    assert!(
        rep_loop
            .error
            .as_deref()
            .is_some_and(|e| e.to_ascii_lowercase().contains("time") || e.to_ascii_lowercase().contains("timeout")),
        "expected turn-duration error, got {:?}",
        rep_loop.error
    );

    // 2. Unbounded recursion trips max_recursion_depth cleanly.
    let cfg_rec = ScriptRunConfig {
        max_recursion_depth: 16,
        ..Default::default()
    };
    let mut t_rec = fast_transport(ipc.clone(), "rec-script", ClaimMode::Normal, routine_rights());
    let rep_rec = run_script("def f(n):\n    return f(n + 1)\nf(0)\n", &cfg_rec, &mut t_rec)
        .await
        .unwrap();
    assert!(!rep_rec.completed);
    assert!(
        rep_rec.error.as_deref().is_some_and(|e| e.contains("RecursionError")),
        "expected RecursionError, got {:?}",
        rep_rec.error
    );

    // 3. Script starts a foreground flight and dies immediately (simulated OOM/crash):
    //    the daemon finishes the active order under guard without pausing.
    let order_req = ScriptRequest::Fly {
        script_id: "dying-script".into(),
        claim_seq: None,
        order_id: "dying-script:1".into(),
        steps: parse_mission_str(r#"[{"do": "flight", "to": "point", "point": [800.0, 0.0, 0.0]}]"#).unwrap(),
        requires: Default::default(),
        when_attacked: None,
        max_death_chance: None, raider_outlook_s: None, loot_kills: None, max_gear_loss_chance: None,
        avoid_zones: Vec::new(),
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
        allow_rights: routine_rights(),
        mode: ClaimMode::Normal,
    };
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let submit = async {
        let resp = ipc.round_trip("die-1", order_req, Duration::from_secs(5)).await.unwrap();
        assert!(matches!(resp, ScriptResponse::Accepted { .. }), "{resp:?}");
        // Script process "dies" right here (never polls again). Wait until daemon finishes order.
        loop {
            tokio::time::sleep(Duration::from_millis(200)).await;
            if let Ok(saved) = ArbiterState::load(&config.status_file.with_file_name("daemon_state.json"))
                && saved.order_outcomes.contains_key("dying-script:1")
            {
                let _ = stop_tx.send(());
                break;
            }
        }
    };
    let ((), state) = tokio::join!(submit, run_daemon_until(&mut game, &config, &overlay, stop_rx));
    assert_eq!(state.order_outcomes["dying-script:1"].state, OrderState::Done);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn script_sleeps_one_hour_without_tripping_limits_and_keeps_claim() {
    let (dir, config) = in_folder("script_sleep_hour");
    let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
    let overlay = LocalOverlay::default();
    let mut game = LeapGame::new([0.0, 0.0, 0.0], [500.0, 0.0, 0.0], 40.0);

    let source = r#"
r1 = fly(flight(to="point", point=[200.0, 0.0, 0.0]))
assert r1.done
sleep(3600)
r2 = fly(flight(to="point", point=[400.0, 0.0, 0.0]))
assert r2.done
"#;
    let cfg = ScriptRunConfig {
        script_id: "sleeper".into(),
        max_turn_duration: Duration::from_secs(2),
        heartbeat_interval: Duration::from_secs(60),
        ..Default::default()
    };
    let mut t1 = fast_transport(ipc.clone(), &cfg.script_id, ClaimMode::Normal, routine_rights());
    let (stop_tx, stop_rx) = oneshot::channel::<()>();

    let daemon = run_daemon_until(&mut game, &config, &overlay, stop_rx);
    let script = async {
        let rep = run_script(source, &cfg, &mut t1).await.unwrap();
        let _ = stop_tx.send(());
        rep
    };
    let (_state, report) = tokio::join!(daemon, script);
    assert!(report.completed, "1-hour sleep must succeed without eviction or timeout: {report:?}");
    assert_eq!(report.orders_sent, 2);
    assert!(report.outcomes.iter().all(|o| o.state == OrderState::Done));
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn lapsed_claim_reclaims_if_idle_and_ends_with_claim_lost_if_another_flew() {
    let (dir, config) = in_folder("script_lapse");
    let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
    let overlay = LocalOverlay::default();
    let mut game = LeapGame::new([0.0, 0.0, 0.0], [600.0, 0.0, 0.0], 40.0);

    let fly_req = |sid: &str, oid: &str, x: f64, seq: Option<u64>| ScriptRequest::Fly {
        script_id: sid.into(),
        claim_seq: seq,
        order_id: oid.into(),
        steps: parse_mission_str(&format!(r#"[{{"do": "flight", "to": "point", "point": [{x}, 0.0, 0.0]}}]"#)).unwrap(),
        requires: Default::default(),
        when_attacked: None,
        max_death_chance: None, raider_outlook_s: None, loot_kills: None, max_gear_loss_chance: None,
        avoid_zones: Vec::new(),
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
        allow_rights: routine_rights(),
        mode: ClaimMode::Normal,
    };

    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let daemon = run_daemon_until(&mut game, &config, &overlay, stop_rx);

    let driver = async {
        // Case A: Script A flies order 1, finishes, goes silent > 5 minutes, nobody else flies -> reclaims.
        let resp = ipc.round_trip("a1", fly_req("script-a", "a:1", 200.0, None), Duration::from_secs(5)).await.unwrap();
        let ScriptResponse::Accepted { claim_seq, .. } = resp else { panic!("{resp:?}") };
        let seq_a = claim_seq.expect("foreground travel must acquire a ship claim");

        // Wait for a:1 to finish.
        loop {
            tokio::time::sleep(Duration::from_millis(100)).await;
            if matches!(ipc.peek_poll_state("script-a", "a:1"), Some(ScriptResponse::Outcome { .. })) {
                break;
            }
        }

        // Advance past CLAIM_LAPSE_MS (5 minutes + 10 s) with zero heartbeats.
        tokio::time::sleep(Duration::from_millis(CLAIM_LAPSE_MS + 10_000)).await;

        // Nobody else flew -> Script A reclaims with its old claim_seq.
        let resp_reclaim = ipc.round_trip("a2", fly_req("script-a", "a:2", 300.0, Some(seq_a)), Duration::from_secs(30)).await.unwrap();
        assert!(matches!(resp_reclaim, ScriptResponse::Accepted { claim_seq: Some(s), .. } if s == seq_a), "{resp_reclaim:?}");
        loop {
            tokio::time::sleep(Duration::from_millis(100)).await;
            if matches!(ipc.peek_poll_state("script-a", "a:2"), Some(ScriptResponse::Outcome { .. })) {
                break;
            }
        }

        // Case B: Script A lapses again, Script B flies while A is silent -> Script A returns and is evicted (claim_lost).
        tokio::time::sleep(Duration::from_millis(CLAIM_LAPSE_MS + 10_000)).await;
        let resp_b = ipc.round_trip("b1", fly_req("script-b", "b:1", 400.0, None), Duration::from_secs(30)).await.unwrap();
        assert!(matches!(resp_b, ScriptResponse::Accepted { .. }), "{resp_b:?}");
        loop {
            tokio::time::sleep(Duration::from_millis(100)).await;
            if matches!(ipc.peek_poll_state("script-b", "b:1"), Some(ScriptResponse::Outcome { .. })) {
                break;
            }
        }
        // Script B releases its claim cleanly; now Script A tries to return with stale seq_a.
        let _ = ipc.round_trip("b-rel", ScriptRequest::Release { script_id: "script-b".into(), claim_seq: None }, Duration::from_secs(30)).await;
        let resp_a_late = ipc.round_trip("a3", fly_req("script-a", "a:3", 500.0, Some(seq_a)), Duration::from_secs(30)).await.unwrap();
        assert!(
            matches!(resp_a_late, ScriptResponse::Evicted { .. }),
            "returning script after another flew must be evicted: {resp_a_late:?}"
        );
        let _ = stop_tx.send(());
    };

    let (_state, ()) = tokio::join!(daemon, driver);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn go_home_at_home_ends_at_once_as_done_with_zero_casts_or_flights() {
    let (dir, config) = in_folder("script_go_home");
    let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
    let home = [10_000.0, 0.0, 0.0];
    let mut overlay = LocalOverlay::default();
    overlay.fuel.home_system_id = Some(SYS_A);
    overlay.fuel.home_point = Some(home);
    let mut game = LeapGame::new(home, [500_000.0, 0.0, 0.0], 0.0);

    let cfg = ScriptRunConfig { script_id: "home-check".into(), ..Default::default() };
    let mut transport = fast_transport(ipc.clone(), &cfg.script_id, ClaimMode::Normal, routine_rights());
    let (stop_tx, stop_rx) = oneshot::channel::<()>();

    let daemon = run_daemon_until(&mut game, &config, &overlay, stop_rx);
    let script = async {
        let rep = run_script("r = fly(flight(to='home'))\nassert r.done\n", &cfg, &mut transport)
            .await
            .unwrap();
        let _ = stop_tx.send(());
        rep
    };
    let (_state, report) = tokio::join!(daemon, script);
    assert!(report.completed, "{report:?}");
    assert_eq!(report.outcomes.len(), 1);
    assert_eq!(report.outcomes[0].state, OrderState::Done);
    assert!(game.casts.is_empty(), "must cast 0 times when already at home");
    assert_eq!(game.position, home, "must not move when already at home");
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn two_scripts_contention_refuse_next_and_replace() {
    let (dir, config) = in_folder("script_contention");
    let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
    let overlay = LocalOverlay::default();
    let mut game = LeapGame::new([0.0, 0.0, 0.0], [500.0, 0.0, 0.0], 40.0);
    let (stop_tx, stop_rx) = oneshot::channel::<()>();

    // Script 1 claims ship with a foreground travel and sleeps 3 s; Script 2 (Normal) is refused
    // with ship_claimed; Script 3 (--next) queues until Script 1 finishes and then succeeds;
    // Script 4 claims ship, then Script 5 (--replace) evicts Script 4.
    let s1_src = "r = fly(flight(to='point', point=[100.0, 0.0, 0.0]))\nassert r.done\nsleep(3)\n";
    let s2_src = "r = fly(flight(to='point', point=[200.0, 0.0, 0.0]))\nassert r.state == 'refused' and r.reason == 'ship_claimed', f'{r.state}:{r.reason}'\n";
    let s3_src = "r = fly(flight(to='point', point=[250.0, 0.0, 0.0]))\nassert r.done\n";

    let mut t1 = fast_transport(ipc.clone(), "s1", ClaimMode::Normal, routine_rights());
    let mut t2 = fast_transport(ipc.clone(), "s2", ClaimMode::Normal, routine_rights());
    let mut t3 = fast_transport(ipc.clone(), "s3", ClaimMode::Next, routine_rights());

    let daemon = run_daemon_until(&mut game, &config, &overlay, stop_rx);
    let scripts = async {
        let c1 = ScriptRunConfig { script_id: "s1".into(), ..Default::default() };
        let c2 = ScriptRunConfig { script_id: "s2".into(), ..Default::default() };
        let c3 = ScriptRunConfig { script_id: "s3".into(), ..Default::default() };

        let f1 = run_script(s1_src, &c1, &mut t1);
        let f23 = async {
            tokio::time::sleep(Duration::from_millis(500)).await;
            let r2 = run_script(s2_src, &c2, &mut t2).await.unwrap();
            let r3 = run_script(s3_src, &c3, &mut t3).await.unwrap();
            (r2, r3)
        };
        let (r1, (r2, r3)) = tokio::join!(f1, f23);
        let r1 = r1.unwrap();
        assert!(r1.completed, "s1: {r1:?}");
        assert!(r2.completed, "s2 should observe refused/ship_claimed: {r2:?}");
        assert!(r3.completed, "s3 (--next) should run after s1 releases: {r3:?}");

        // Now test --replace: s4 takes ship and sleeps; s5 (--replace) evicts s4.
        let mut t4 = fast_transport(ipc.clone(), "s4", ClaimMode::Normal, routine_rights());
        let mut t5 = fast_transport(ipc.clone(), "s5", ClaimMode::Replace, routine_rights());
        let c4 = ScriptRunConfig { script_id: "s4".into(), heartbeat_interval: Duration::from_millis(200), ..Default::default() };
        let c5 = ScriptRunConfig { script_id: "s5".into(), ..Default::default() };
        let f4 = run_script("fly(flight(to='point', point=[300.0, 0.0, 0.0]))\nsleep(5)\nfly(flight(to='point', point=[350.0, 0.0, 0.0]))\n", &c4, &mut t4);
        let f5 = async {
            tokio::time::sleep(Duration::from_millis(1_500)).await;
            run_script("r = fly(flight(to='point', point=[400.0, 0.0, 0.0]))\nassert r.done\n", &c5, &mut t5).await.unwrap()
        };
        let (r4, r5) = tokio::join!(f4, f5);
        let r4 = r4.unwrap();
        assert!(r4.evicted_reason.is_some(), "s4 must be evicted by --replace: {r4:?}");
        assert!(r5.completed, "s5 (--replace) must complete: {r5:?}");
        let _ = stop_tx.send(());
    };

    let (_state, ()) = tokio::join!(daemon, scripts);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn background_craft_runs_beside_claimed_flight_without_claim() {
    let (dir, config) = in_folder("script_bg_craft");
    let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
    let overlay = LocalOverlay::default();
    let mut game = LeapGame::new([0.0, 0.0, 0.0], [500.0, 0.0, 0.0], 40.0);
    let (stop_tx, stop_rx) = oneshot::channel::<()>();

    let daemon = run_daemon_until(&mut game, &config, &overlay, stop_rx);
    let scripts = async {
        // Script A holds the ship claim with a foreground travel while sleeping.
        let mut ta = fast_transport(ipc.clone(), "holder", ClaimMode::Normal, routine_rights());
        let mut tb = fast_transport(ipc.clone(), "bg-printer", ClaimMode::Normal, routine_rights());
        let ca = ScriptRunConfig { script_id: "holder".into(), ..Default::default() };
        let cb = ScriptRunConfig { script_id: "bg-printer".into(), ..Default::default() };

        let fa = run_script("fly(flight(to='point', point=[100.0, 0.0, 0.0]))\nsleep(3)\n", &ca, &mut ta);
        let fb = async {
            tokio::time::sleep(Duration::from_millis(1_000)).await;
            // Background machine-only step requires no claim and runs right beside holder!
            run_script("r = fly(finish_orders())\nassert r.state != 'refused' or r.reason != 'ship_claimed', f'{r.state}:{r.reason}'\n", &cb, &mut tb).await.unwrap()
        };
        let (ra, rb) = tokio::join!(fa, fb);
        assert!(ra.unwrap().completed);
        assert!(rb.completed, "background machine step must not be blocked by ship_claimed: {rb:?}");
        let _ = stop_tx.send(());
    };
    let (_state, ()) = tokio::join!(daemon, scripts);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn owner_takeover_via_stop_and_stack_evicts_script_with_owner_stopped() {
    let (dir, config) = in_folder("script_owner_takeover");
    let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
    let overlay = LocalOverlay::default();
    let mut game = LeapGame::new([0.0, 0.0, 0.0], [500.0, 0.0, 0.0], 40.0);
    let (stop_tx, stop_rx) = oneshot::channel::<()>();

    // Owner adds a foreground mission to stack.toml while a script holds the ship -> script evicted.
    let daemon = run_daemon_until(&mut game, &config, &overlay, stop_rx);
    let script_and_owner = async {
        let mut t = fast_transport(ipc.clone(), "owned-script", ClaimMode::Normal, routine_rights());
        let cfg = ScriptRunConfig {
            script_id: "owned-script".into(),
            heartbeat_interval: Duration::from_millis(200),
            ..Default::default()
        };
        let run = run_script(
            "fly(flight(to='point', point=[100.0, 0.0, 0.0]))\nsleep(5)\nfly(flight(to='point', point=[200.0, 0.0, 0.0]))\n",
            &cfg,
            &mut t,
        );
        let takeover = async {
            tokio::time::sleep(Duration::from_millis(1_500)).await;
            put_on_stack(&dir, r#"[{"do": "flight", "to": "point", "point": [300.0, 0.0, 0.0]}]"#);
        };
        let (rep, ()) = tokio::join!(run, takeover);
        let rep = rep.unwrap();
        assert!(rep.evicted_reason.is_some(), "owner stack takeover must evict active script: {rep:?}");
        let _ = stop_tx.send(());
    };
    let (_state, ()) = tokio::join!(daemon, script_and_owner);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Simulated flaky comms transport that drops the link after `Fly` is delivered and reconnects
/// on poll, verifying the daemon finishes the order under guard and never flies it twice.
struct FlakyCommsTransport {
    inner: LocalDaemonTransport,
    drops_remaining: Arc<AtomicUsize>,
    fly_calls: Arc<AtomicUsize>,
}

impl ScriptTransport for FlakyCommsTransport {
    async fn fly(
        &mut self,
        order_id: &str,
        steps: Vec<MissionStep>,
        opts: FlyOptions,
    ) -> Result<OrderOutcome> {
        self.fly_calls.fetch_add(1, Ordering::Relaxed);
        // Simulate first Fly reaching the daemon while the return reply is dropped on the link:
        // send Fly once directly, drop the reply, then re-enter LocalDaemonTransport::fly with the
        // EXACT SAME order_id (matching CommsScriptTransport's reconnect retry).
        let req = ScriptRequest::Fly {
            script_id: self.inner.script_id.clone(),
            claim_seq: self.inner.claim_seq,
            order_id: order_id.to_owned(),
            steps: steps.clone(),
            requires: Box::new(opts.requires.clone()),
            when_attacked: opts.when_attacked,
            max_death_chance: opts.max_death_chance,
            raider_outlook_s: opts.raider_outlook_s,
            loot_kills: opts.loot_kills.map(Box::new),
            max_gear_loss_chance: opts.max_gear_loss_chance,
            avoid_zones: opts.avoid_zones.clone(),
            override_escape: opts.override_escape,
            shield_on_failure: opts.shield_on_failure,
            fuel_reserve_kg: opts.fuel_reserve_kg,
            return_casts: opts.return_casts,
            max_shell_injuries: opts.max_shell_injuries,
            on_stranger: opts.on_stranger.clone().map(Box::new),
            on_escape: opts.on_escape.clone().map(Box::new),
            check_in_every_s: opts.check_in_every_s,
            stuck_after_check_ins: opts.stuck_after_check_ins,
            switch_wait_s: opts.switch_wait_s,
            max_online_leaps: opts.max_online_leaps,
            allow_rights: self.inner.allow_rights.clone(),
            mode: self.inner.mode,
        };
        let _dropped_reply = self
            .inner
            .ipc
            .round_trip("flaky-initial", req, Duration::from_secs(5))
            .await?;
        if self.drops_remaining.load(Ordering::Relaxed) > 0 {
            self.drops_remaining.fetch_sub(1, Ordering::Relaxed);
            // Link is offline while the remote ship finishes the order under its own guard.
            tokio::time::sleep(Duration::from_secs(3)).await;
        }
        // Reconnect and re-send/poll with the exact same order_id -> daemon returns stored outcome.
        self.inner.fly(order_id, steps, opts).await
    }

    async fn see(&mut self, what: &str) -> Result<Value> {
        self.inner.see(what).await
    }

    async fn heartbeat(&mut self) -> Result<HeartbeatStatus> {
        self.inner.heartbeat().await
    }

    async fn release(&mut self) -> Result<()> {
        self.inner.release().await
    }

    fn has_claim(&self) -> bool {
        self.inner.has_claim()
    }
}

#[tokio::test(start_paused = true)]
async fn link_lost_mid_order_reconnects_under_same_order_id_without_double_flying() {
    let (dir, config) = in_folder("script_link_lost");
    let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
    let overlay = LocalOverlay::default();
    let mut game = LeapGame::new([0.0, 0.0, 0.0], [800.0, 0.0, 0.0], 40.0);
    let (stop_tx, stop_rx) = oneshot::channel::<()>();

    let daemon = run_daemon_until(&mut game, &config, &overlay, stop_rx);
    let mut flaky = FlakyCommsTransport {
        inner: fast_transport(ipc.clone(), "remote-script", ClaimMode::Normal, routine_rights()),
        drops_remaining: Arc::new(AtomicUsize::new(1)),
        fly_calls: Arc::new(AtomicUsize::new(0)),
    };
    let cfg = ScriptRunConfig { script_id: "remote-script".into(), ..Default::default() };
    let script = async {
        let rep = run_script("r = fly(flight(to='point', point=[800.0, 0.0, 0.0]))\nassert r.done\n", &cfg, &mut flaky)
            .await
            .unwrap();
        let _ = stop_tx.send(());
        rep
    };
    let (state, rep) = tokio::join!(daemon, script);
    assert!(rep.completed, "{rep:?}");
    assert_eq!(rep.orders_sent, 1);
    assert_eq!(state.order_outcomes["remote-script:1"].state, OrderState::Done);
    assert!(norm(sub(game.position, [800.0, 0.0, 0.0])) < 250.0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn attack_player_refused_without_right_and_json_wrapper_fuel_advisory_unknown_step() {
    let (dir, config) = in_folder("script_rights_and_json");
    let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
    let mut overlay = LocalOverlay::default();
    overlay.fuel.home_system_id = Some(SYS_A);
    overlay.fuel.home_point = Some([500_000.0, 0.0, 0.0]);
    let mut game = LeapGame::new([0.0, 0.0, 0.0], [500_000.0, 0.0, 0.0], 40.0);
    game.fuel_kg = 100.0; // Below return-home reserve -> triggers fuel advisory without refusing.
    let (stop_tx, stop_rx) = oneshot::channel::<()>();

    let daemon = run_daemon_until(&mut game, &config, &overlay, stop_rx);
    let checks = async {
        // 1. Attack on a player without Right::AttackPlayer is refused with missing_right.
        let mut t_no_right = fast_transport(ipc.clone(), "pvp-denied", ClaimMode::Normal, routine_rights());
        let cfg1 = ScriptRunConfig { script_id: "pvp-denied".into(), ..Default::default() };
        let rep1 = run_script(
            "r = fly(kite_drill(pilot=42))\nassert r.state == 'refused' and r.reason == 'missing_right', f'{r.state}:{r.reason}'\n",
            &cfg1,
            &mut t_no_right,
        )
        .await
        .unwrap();
        assert!(rep1.completed, "attack without right must be refused as missing_right: {rep1:?}");

        // 2. Unknown step name and unknown field are refused with valid names/fields.
        let mut t_bad = fast_transport(ipc.clone(), "bad-step", ClaimMode::Normal, routine_rights());
        let cfg2 = ScriptRunConfig { script_id: "bad-step".into(), ..Default::default() };
        let rep2 = run_script(
            "r = fly(wait(bogus_field=1))\n",
            &cfg2,
            &mut t_bad,
        )
        .await
        .unwrap();
        assert!(!rep2.completed);
        assert!(
            rep2.error.as_deref().is_some_and(|e| e.contains("valid fields")),
            "unknown field must name valid fields: {:?}",
            rep2.error
        );

        // 3. Existing JSON step list with `requires` gets the same requirement check.
        let json_path = dir.join("req.json");
        std::fs::write(
            &json_path,
            r#"{"requires": {"modules": ["Nonexistent Supermodule"]}, "steps": [{"do": "wait", "seconds": 1, "reason": "hold_in_shade", "until": "timer_elapsed"}]}"#,
        )
        .unwrap();
        let (wrapped_src, wrapped_args) = load_script_or_json(&json_path).unwrap();
        let mut t_req = fast_transport(ipc.clone(), "json-req", ClaimMode::Normal, routine_rights());
        let cfg3 = ScriptRunConfig {
            script_id: "json-req".into(),
            args: wrapped_args,
            ..Default::default()
        };
        let rep3 = run_script(&wrapped_src, &cfg3, &mut t_req).await.unwrap();
        assert!(!rep3.completed);
        assert_eq!(rep3.outcomes[0].state, OrderState::Refused);
        assert_eq!(rep3.outcomes[0].reason, "missing_requirement");

        // 4. Valid JSON step list runs and carries fuel-home advisory in text without refusing.
        let ok_path = dir.join("ok.json");
        std::fs::write(&ok_path, r#"[{"do": "wait", "seconds": 1, "reason": "hold_in_shade", "until": "timer_elapsed"}]"#).unwrap();
        let (ok_src, ok_args) = load_script_or_json(&ok_path).unwrap();
        let mut t_ok = fast_transport(ipc.clone(), "json-ok", ClaimMode::Normal, routine_rights());
        let cfg4 = ScriptRunConfig {
            script_id: "json-ok".into(),
            args: ok_args,
            ..Default::default()
        };
        let rep4 = run_script(&ok_src, &cfg4, &mut t_ok).await.unwrap();
        assert!(rep4.completed, "{rep4:?}");
        assert_eq!(rep4.outcomes[0].state, OrderState::Done);
        assert!(
            rep4.outcomes[0].text.contains("fuel advisory"),
            "expected fuel advisory in text, got {:?}",
            rep4.outcomes[0].text
        );

        // 5. see("ship") returns structured telemetry including sublight and leap max speed.
        let mut t_see = fast_transport(ipc.clone(), "see-test", ClaimMode::Normal, routine_rights());
        let cfg5 = ScriptRunConfig { script_id: "see-test".into(), ..Default::default() };
        let rep5 = run_script(
            "s = see('ship')\nassert s['in_space'] is True and 'fuel_kg' in s and 'max_speed_mps' in s and 'leap_max_speed_mps' in s and 'has_online_leap' in s\n",
            &cfg5,
            &mut t_see,
        )
        .await
        .unwrap();
        assert!(rep5.completed, "{rep5:?}");

        let _ = stop_tx.send(());
    };
    let (_state, ()) = tokio::join!(daemon, checks);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn leave_only_higher_death_chance_and_fight_risk_rights_threshold_on_local_path() {
    use crate::step::Right;

    // Part 1: default overlay (fight_risk_rights_above unset -> 0.10), sender without Fire or AttackPlayer.
    {
        let (dir, config) = in_folder("leave_only_risk_local_default");
        let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
        let overlay = LocalOverlay::default();
        let mut game = LeapGame::new([0.0, 0.0, 0.0], [500_000.0, 0.0, 0.0], 40.0);
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let daemon = run_daemon_until(&mut game, &config, &overlay, stop_rx);
        let checks = async {
            let no_combat = vec![Right::LeaveSystem, Right::Shield];
            let mut t = fast_transport(ipc.clone(), "leave-15", ClaimMode::Normal, no_combat);
            let cfg = ScriptRunConfig { script_id: "leave-15".into(), ..Default::default() };
            let rep = run_script(
                r#"
r1 = fly(wait(seconds=1, reason="hold_in_shade", until="timer_elapsed"), when_attacked="leave", max_death_chance=0.15)
assert r1.state == "done", f"leave-only 0.15 must succeed: {r1.state}:{r1.reason}:{r1.text}"

r2 = fly(wait(seconds=1, reason="hold_in_shade", until="timer_elapsed"), when_attacked="defend", max_death_chance=0.15)
assert r2.state == "refused" and r2.reason == "missing_right", f"defend 0.15 must be refused: {r2.state}:{r2.reason}"

r3 = fly(kite_drill(), when_attacked="leave", max_death_chance=0.15)
assert r3.state == "refused" and r3.reason == "missing_right", f"attack step 0.15 must be refused: {r3.state}:{r3.reason}"
"#,
                &cfg,
                &mut t,
            )
            .await
            .unwrap();
            assert!(rep.completed, "default-threshold checks failed: {rep:?}");
            let _ = stop_tx.send(());
        };
        let (_state, ()) = tokio::join!(daemon, checks);
        let _ = std::fs::remove_dir_all(&dir);
    }

    // Part 2: owner raises fight_risk_rights_above = 0.25 on overlay -> NPC kite_drill at 0.15
    // passes without AttackPlayer, while 0.30 is still refused with missing_right.
    {
        let (dir, config) = in_folder("leave_only_risk_local_threshold");
        let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
        let overlay = LocalOverlay {
            fight_risk_rights_above: Some(0.25),
            ..LocalOverlay::default()
        };
        let mut game = LeapGame::new([0.0, 0.0, 0.0], [500_000.0, 0.0, 0.0], 40.0);
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let daemon = run_daemon_until(&mut game, &config, &overlay, stop_rx);
        let checks = async {
            let mut t = fast_transport(ipc.clone(), "thr-25", ClaimMode::Normal, routine_rights());
            let cfg = ScriptRunConfig { script_id: "thr-25".into(), ..Default::default() };
            let rep = run_script(
                r#"
r_ok = fly(kite_drill(watch_s=1), when_attacked="leave", max_death_chance=0.15)
assert r_ok.reason != "missing_right", f"0.15 <= 0.25 must not be refused for missing_right: {r_ok.state}:{r_ok.reason}:{r_ok.text}"

r_over = fly(kite_drill(watch_s=1), when_attacked="leave", max_death_chance=0.30)
assert r_over.state == "refused" and r_over.reason == "missing_right", f"0.30 > 0.25 must be refused: {r_over.state}:{r_over.reason}"
"#,
                &cfg,
                &mut t,
            )
            .await
            .unwrap();
            assert!(rep.completed, "raised-threshold checks failed: {rep:?}");
            let _ = stop_tx.send(());
        };
        let (_state, ()) = tokio::join!(daemon, checks);
        let _ = std::fs::remove_dir_all(&dir);
    }

    // Part 3: under an accepted leave-only order (when_attacked="leave", max_death_chance=0.15)
    // without Fire or AttackPlayer, even on a ship with a fitted Railgun and standing
    // overlay.when_attacked = Defend, when a hostile player attacks the ship it never fires on
    // or targets a player.
    {
        let (dir, config) = in_folder("leave_only_risk_never_fires");
        let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
        let overlay = LocalOverlay {
            when_attacked: crate::duel::WhenAttacked::Defend,
            ..LocalOverlay::default()
        };
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [600_000.0, 0.0, 0.0], 0.0);
        game.fit_railgun("activate_module");
        game.players = vec![("Raider", [500_000.0, 0.0, 22_000.0], [0.0; 3])];
        game.later = vec![(1.0, |game| {
            game.attackers = vec!["Raider"];
            game.ship.hull_damage += 26.0;
            game.tell_of_hit("26 from Raider [TAG] - Cutting Laser - Hits");
        })];
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let daemon = run_daemon_until(&mut game, &config, &overlay, stop_rx);
        let checks = async {
            let no_combat = vec![Right::LeaveSystem, Right::Shield];
            let mut t = fast_transport(ipc.clone(), "leave-never-fire", ClaimMode::Normal, no_combat);
            let cfg = ScriptRunConfig { script_id: "leave-never-fire".into(), ..Default::default() };
            let _ = tokio::time::timeout(
                Duration::from_secs(10),
                run_script(
                    r#"
r = fly(flight(to="point", point=[520000.0, 0.0, 0.0], gap=100), when_attacked="leave", max_death_chance=0.15)
assert r.reason != "missing_right", f"leave-only order must not be refused: {r.state}:{r.reason}"
"#,
                    &cfg,
                    &mut t,
                ),
            )
            .await;
            let _ = stop_tx.send(());
        };
        let (_state, ()) = tokio::join!(daemon, checks);
        assert_eq!(
            game.calls.get("fire_weapon").copied().unwrap_or(0),
            0,
            "leave-only order must never fire on a player: {:?}",
            game.calls
        );
        assert_eq!(
            game.calls.get("lock_target").copied().unwrap_or(0),
            0,
            "leave-only order must never lock a player: {:?}",
            game.calls
        );
        let railgun_shots = game
            .calls
            .get("activate_module")
            .copied()
            .unwrap_or(0)
            .saturating_sub(game.engaged.len());
        assert_eq!(
            railgun_shots,
            0,
            "leave-only order must never activate a weapon on a player: calls={:?} leap_engaged={}",
            game.calls,
            game.engaged.len()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[tokio::test(start_paused = true)]
async fn harvest_zero_gain_fails_with_nothing_to_harvest() {
    let (dir, config) = in_folder("script_harvest_zero");
    let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
    let overlay = LocalOverlay::default();
    let mut game = LeapGame::new([0.0, 0.0, 0.0], [500.0, 0.0, 0.0], 40.0);
    // Add an online Cutting Laser so harvest runs the search and finds 0 rocks -> nothing_to_harvest.
    game.mock.set_default(
        "list_modules",
        json!({"modules": [{"module_id": "laser-1", "type_name": "Cutting Laser", "online": true}]}),
    );
    game.mock.set_default(
        "list_charges",
        json!({"loaded": {"type_name": "M-Lens", "health": 1.0}, "available": []}),
    );
    let (stop_tx, stop_rx) = oneshot::channel::<()>();

    let daemon = run_daemon_until(&mut game, &config, &overlay, stop_rx);
    let script = async {
        let mut t = fast_transport(ipc.clone(), "miner", ClaimMode::Normal, routine_rights());
        let cfg = ScriptRunConfig { script_id: "miner".into(), ..Default::default() };
        let rep = run_script(
            "r = fly(harvest(kind='Spar', max_cuts=1))\nassert r.state == 'failed' and r.reason == 'nothing_to_harvest', f'{r.state}:{r.reason}:{r.text}'\n",
            &cfg,
            &mut t,
        )
        .await
        .unwrap();
        let _ = stop_tx.send(());
        rep
    };
    let (_state, rep) = tokio::join!(daemon, script);
    assert!(rep.completed, "script should observe failed/nothing_to_harvest: {rep:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn daemon_killed_after_start_job_accepted_recovers_without_starting_twice() {
    // 1. Craft crash: daemon dispatches `start_job` (game accepts and starts printing), then
    //    daemon is hard-killed (dropped WITHOUT calling state.save()) BEFORE booking the answer.
    //    Fresh daemon loads only what was persisted before dispatch, adopts the live printer job,
    //    collects once, and NEVER calls `start_job` a second time.
    let (dir, config) = in_folder("script_craft_crash");
    let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
    let overlay = LocalOverlay::default();
    let mut game = LeapGame::new([0.0, 0.0, 0.0], [500.0, 0.0, 0.0], 40.0);
    {
        let mut p = game.printer.borrow_mut();
        p.job_s = Some(8.0);
        p.is_for_emergencies = true;
    }
    let printer = Rc::clone(&game.printer);
    let (stop_tx, stop_rx) = oneshot::channel::<()>();

    let daemon_task = async {
        // Phase 1: run until `start_job` is accepted by the game (printer.started.len() == 1),
        // then drop the session immediately WITHOUT calling state.save()!
        {
            let mut s1 = begin(&mut game, &config, &overlay).await;
            tokio::select! {
                _ = s1.run() => {}
                _ = async {
                    loop {
                        tokio::time::sleep(Duration::from_millis(50)).await;
                        if !printer.borrow().started.is_empty() {
                            break;
                        }
                    }
                } => {}
            }
        }
        // Phase 2: fresh daemon starts from disk only, adopts the running job, collects it once.
        run_daemon_until(&mut game, &config, &overlay, stop_rx).await
    };
    let script_task = async {
        let mut t = fast_transport(ipc.clone(), "crafter", ClaimMode::Normal, routine_rights());
        let cfg = ScriptRunConfig { script_id: "crafter".into(), ..Default::default() };
        let rep = run_script(
            "r = fly(craft(module='Emergency Printer', recipe_id=300, runs=1))\nassert r.done, f'{r.state}:{r.reason}:{r.text}'\n",
            &cfg,
            &mut t,
        )
        .await
        .unwrap();
        let _ = stop_tx.send(());
        rep
    };
    let (_state, rep) = tokio::join!(daemon_task, script_task);
    assert!(rep.completed, "craft script should recover cleanly after crash: {rep:?}");
    assert_eq!(
        game.printer.borrow().started.len(),
        1,
        "start_job must be called ONCE across mid-craft daemon crash, got {:?}",
        game.printer.borrow().started
    );
    let _ = std::fs::remove_dir_all(&dir);

    // 2. Non-idempotent step crash (`can_put`): simulate persisted state where `can_put` was
    //    marked `in_flight` right before the daemon died; restarted daemon must refuse to run
    //    `can_put` a second time and fail the order with `outcome_unknown`.
    let (dir2, config2) = in_folder("script_can_put_crash");
    let state_path2 = config2.status_file.with_file_name("daemon_state.json");
    let mut pre = ArbiterState {
        file: Some(state_path2.clone()),
        ..ArbiterState::default()
    };
    let mut goal = mission_to_active_goal(
        "canner:1",
        2,
        "order-canner:1",
        &parse_mission_str(r#"[{"do": "can_put", "items": {"Water": 50}}]"#).unwrap(),
    )
    .unwrap();
    goal.order_id = Some("canner:1".into());
    goal.script_id = Some("canner".into());
    let can_put_step = match &goal.goal {
        GoalKind::DelegatedStep { step, .. } => {
            assert!(crate::arbiter::step_is_non_idempotent(step));
            step.clone()
        }
        other => panic!("expected DelegatedStep, got {other:?}"),
    };
    pre.goals.push(goal);
    let fake_win = CommandProposal {
        priority: 2,
        goal_id: "canner:1".into(),
        resource: ResourceSlot::CargoTransfer,
        command: ShipCommand::ExecuteStep {
            step: can_put_step,
            known_wrecks: Vec::new(),
            drill_reach_m: None,
            drill_standoff_m: None,
            has_following_drill: false,
            next_drill_pilot: None,
        },
        reason: "test".into(),
    };
    crate::arbiter::mark_goal_in_flight(&mut pre.goals, &fake_win);
    pre.save().unwrap();

    let mut game2 = LeapGame::new([0.0, 0.0, 0.0], [500.0, 0.0, 0.0], 40.0);
    let (stop2_tx, stop2_rx) = oneshot::channel::<()>();
    let waiter = async {
        loop {
            tokio::time::sleep(Duration::from_millis(100)).await;
            if let Ok(saved) = ArbiterState::load(&state_path2)
                && saved.order_outcomes.contains_key("canner:1")
            {
                let _ = stop2_tx.send(());
                break;
            }
        }
    };
    let (final2, ()) = tokio::join!(run_daemon_until(&mut game2, &config2, &overlay, stop2_rx), waiter);
    let out2 = final2.order_outcomes.get("canner:1").expect("outcome recorded");
    assert_eq!(out2.state, OrderState::Failed);
    assert_eq!(out2.reason, "outcome_unknown", "{out2:?}");
    assert_eq!(game2.calls.get("jettison"), None, "must never re-jettison after crash");
    let _ = std::fs::remove_dir_all(&dir2);
}

#[tokio::test(start_paused = true)]
async fn real_step_errors_produce_expected_reason_codes() {
    let (dir, config) = in_folder("script_real_reasons");
    let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
    let mut overlay = LocalOverlay::default();
    overlay.fuel.home_system_id = Some(SYS_A);
    overlay.fuel.home_point = Some([500_000.0, 0.0, 0.0]);
    overlay.fuel.home_mission = Some("route".into());
    let mut game = LeapGame::new([0.0, 0.0, 0.0], [500.0, 0.0, 0.0], 40.0);
    game.fuel_kg = 0.0; // Empty tank -> cast fails with low_fuel.
    game.mock.set_default(
        "list_industry",
        json!({"modules": [{"module_id": 501, "name": "Emergency Printer", "job": null}]}),
    );
    game.mock.set_default(
        "list_modules",
        json!({"modules": [
            {"module_id": "laser-1", "type_name": "Cutting Laser", "online": true},
            {"module_id": 501, "type_name": "Emergency Printer", "online": true}
        ]}),
    );
    game.mock.set_default(
        "list_charges",
        json!({"loaded": {"type_name": "M-Lens", "health": 1.0}, "available": []}),
    );
    game.mock.set_default(
        "list_cargo",
        json!({
            "items": [{"item_id": 9001, "type_name": "Pyroxenite", "quantity": 10.0, "volume": 5.0, "container_id": 1}],
            "containers": [{"container_id": 1, "capacity": 100.0, "free": 95.0, "dedicated": false}]
        }),
    );
    game.mock.set_default(
        "list_recipes",
        json!({"recipes": [
            {
                "recipe_id": 700,
                "name": "Short Recipe",
                "inputs_per_run": [{"name": "Pyroxenite", "per_run": 50.0, "stacks": [{"item_id": 9001, "type_name": "Pyroxenite", "quantity": 10.0}]}],
                "outputs_per_run": [{"type_name": "Widget", "per_run": 1.0, "volume": 10.0}]
            },
            {
                "recipe_id": 701,
                "name": "Giant Hold",
                "inputs_per_run": [{"name": "Pyroxenite", "per_run": 1.0, "stacks": [{"item_id": 9001, "type_name": "Pyroxenite", "quantity": 10.0}]}],
                "outputs_per_run": [{"type_name": "Cargo Hold", "per_run": 1.0, "volume": 384.0}]
            }
        ]}),
    );
    let (stop_tx, stop_rx) = oneshot::channel::<()>();

    let daemon = run_daemon_until(&mut game, &config, &overlay, stop_rx);
    let script = async {
        let mut t = fast_transport(ipc.clone(), "real-reasons", ClaimMode::Normal, routine_rights());
        let cfg = ScriptRunConfig { script_id: "real-reasons".into(), ..Default::default() };
        let src = r#"
r_harv = fly(harvest(kind='Spar', max_cuts=1))
assert r_harv.state == 'failed' and r_harv.reason == 'nothing_to_harvest', f'harv: {r_harv.state}:{r_harv.reason}:{r_harv.text}'

r_far = fly(flight(to="point", point=[5.0e12, 0.0, 0.0]))
assert r_far.state == 'failed' and r_far.reason == 'way_blocked', f'far: {r_far.state}:{r_far.reason}:{r_far.text}'

r_gone = fly(flight(to="object", target={'assembly': 'Nonexistent Hull XYZ'}))
assert r_gone.state == 'failed' and r_gone.reason == 'target_gone', f'gone: {r_gone.state}:{r_gone.reason}:{r_gone.text}'

r_fuel = fly(cast(point=[1.0e12, 0.0, 0.0], refuel=False))
assert r_fuel.state == 'failed' and r_fuel.reason == 'low_fuel', f'fuel: {r_fuel.state}:{r_fuel.reason}:{r_fuel.text}'

r_mat = fly(craft(module='Emergency Printer', recipe_id=700, runs=1))
assert r_mat.state == 'failed' and r_mat.reason == 'missing_materials', f'mat: {r_mat.state}:{r_mat.reason}:{r_mat.text}'

r_big = fly(craft(module='Emergency Printer', recipe_id=701, runs=1))
assert r_big.state == 'failed' and r_big.reason == 'hold_full', f'big: {r_big.state}:{r_big.reason}:{r_big.text}'
"#;
        let rep = run_script(src, &cfg, &mut t).await.unwrap();
        let _ = stop_tx.send(());
        rep
    };
    let (_state, rep) = tokio::join!(daemon, script);
    assert!(rep.completed, "real step errors must produce expected reason codes: {rep:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn craft_with_when_attacked_claims_and_releases_and_owner_stack_cancels_in_flight_script_step() {
    let (dir, config) = in_folder("script_claim_and_cancel");
    let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
    let overlay = LocalOverlay::default();
    let mut game = LeapGame::new([0.0, 0.0, 0.0], [100_000.0, 0.0, 0.0], 40.0);
    {
        let mut p = game.printer.borrow_mut();
        p.job_s = Some(1.0);
        p.is_for_emergencies = true;
    }
    let (stop_tx, stop_rx) = oneshot::channel::<()>();

    let daemon = run_daemon_until(&mut game, &config, &overlay, stop_rx);
    let run = async {
        // 1. A background `craft` with `when_attacked='fight'` acquires a ship claim via daemon
        //    claim_seq and releases it cleanly on script exit (verifying has_claim() tracks daemon).
        let mut t1 = fast_transport(
            ipc.clone(),
            "combat-craft",
            ClaimMode::Normal,
            Right::ALL.to_vec(),
        );
        let cfg1 = ScriptRunConfig { script_id: "combat-craft".into(), ..Default::default() };
        let rep1 = run_script(
            "r = fly(craft(module='Emergency Printer', recipe_id=300, runs=1), when_attacked='fight')\nassert r.done, f'{r.state}:{r.reason}:{r.text}'\n",
            &cfg1,
            &mut t1,
        )
        .await
        .unwrap();
        assert!(rep1.completed, "{rep1:?}");
        assert!(!t1.has_claim(), "claim must be released when script exits");
        let saved1 = ArbiterState::load(&config.status_file.with_file_name("daemon_state.json")).unwrap();
        assert!(saved1.script_claim.is_none(), "daemon claim must be released cleanly: {:?}", saved1.script_claim);

        // 2. Owner stacking a foreground mission while a long script flight step is running inside
        //    MachineWork::beside cancels the script step promptly and evicts with owner_stopped.
        let mut t2 = fast_transport(ipc.clone(), "long-flight", ClaimMode::Normal, routine_rights());
        let cfg2 = ScriptRunConfig { script_id: "long-flight".into(), ..Default::default() };
        let started = Instant::now();
        let flight = run_script(
            "r = fly(flight(to='point', point=[500000.0, 0.0, 0.0]))\n",
            &cfg2,
            &mut t2,
        );
        let owner_takeover = async {
            tokio::time::sleep(Duration::from_secs(2)).await;
            put_on_stack(&dir, r#"[{"do": "flight", "to": "point", "point": [300.0, 0.0, 0.0]}]"#);
        };
        let (rep2, ()) = tokio::join!(flight, owner_takeover);
        let rep2 = rep2.unwrap();
        assert!(
            rep2.evicted_reason.is_some()
                || rep2.outcomes.iter().any(|o| o.reason == "owner_stopped"),
            "owner stack takeover must evict in-flight script step: {rep2:?}"
        );
        assert!(
            started.elapsed() < Duration::from_secs(15),
            "evicted script step should cancel promptly instead of flying all 100 km, elapsed {:?}",
            started.elapsed()
        );
        let _ = stop_tx.send(());
    };
    let (_state, ()) = tokio::join!(daemon, run);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn repeating_wreck_round_returns_immediately_and_yields_to_claimed_script() {
    let (dir, config) = in_folder("script_wreck_round");
    let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
    let overlay = LocalOverlay::default();
    let mut game = LeapGame::new([0.0, 0.0, 0.0], [500.0, 0.0, 0.0], 40.0);
    let (stop_tx, stop_rx) = oneshot::channel::<()>();

    let daemon = run_daemon_until(&mut game, &config, &overlay, stop_rx);
    let script = async {
        let mut t = fast_transport(ipc.clone(), "wr-launcher", ClaimMode::Normal, routine_rights());
        let cfg = ScriptRunConfig { script_id: "wr-launcher".into(), ..Default::default() };
        let rep = run_script(
            "r = fly(wreck_round(repeat=True, lookouts=[{'point': [200.0, 0.0, 0.0], 'beacons': []}]))\nassert r.done\n",
            &cfg,
            &mut t,
        )
        .await
        .unwrap();
        let _ = stop_tx.send(());
        rep
    };
    let (state, rep) = tokio::join!(daemon, script);
    assert!(rep.completed, "repeating wreck_round must return immediately as done: {rep:?}");
    assert_eq!(rep.outcomes[0].state, OrderState::Done);
    assert!(
        state.script_claim.is_none(),
        "launching repeating wreck_round must not hold an exclusive script claim"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn opportunistic_attack_over_five_minutes_interrupts_script_trip_keeps_claim_and_runs_machine_mission() {
    let (dir, mut config) = in_folder("script_opportunistic_layered");
    let ipc = ScriptIpcPaths::from_status_file(&config.status_file);

    // DuelPolicy approving a solo "Raider" target for at least 1 hour.
    let policy_path = dir.join("duel_policy.json");
    let until_s = (now_ms() / 1_000).saturating_add(3_600);
    let policy = json!({
        "schema": "ghost.duel_policy.v1",
        "valid_until_utc": format!("unix:{until_s}"),
        "pilots": {"Raider": {"range_policy": [{"max_range_m": 50_000.0, "action": "hold_fire", "lose_p90": 0.01, "leave_lose_p90": 0.30}]}},
        "strategies": {"stand": ["otherwise: hold"]},
        "openings": {"Raider": {"pilot": "Raider", "opens": [{"max_range_m": 50_000.0, "ways": [{"way": "stand", "retreat_hp_frac": 0.8, "kills": [1.0], "dies": [0.0]}]}]}}
    });
    std::fs::write(&policy_path, policy.to_string()).unwrap();
    config.duel_policy_path = Some(policy_path.clone());

    let overlay = LocalOverlay {
        opportunistic_attack: true,
        duel_policy_path: Some(policy_path.display().to_string()),
        ..Default::default()
    };

    // Put a background machine mission on stack.toml beside the script's trip.
    let craft_path = dir.join("bg_craft.json");
    std::fs::write(
        &craft_path,
        r#"[{"do": "craft", "module": "Emergency Printer", "recipe_id": 300, "runs": 1}]"#,
    )
    .unwrap();
    crate::stack::save_stack_file(
        &config.stack_file,
        &crate::stack::StackFile {
            format: 1,
            missions: vec![crate::stack::StackFileEntry {
                assignment_id: None,
                id: "bg-print".into(),
                priority: 2,
                path: "bg_craft.json".into(),
                params: std::collections::BTreeMap::new(),
            }],
        },
    )
    .unwrap();

    // Ship with online Railgun + plenty of slugs + Emergency Printer; a qualifying solo player
    // appears mid-trip and survives for > 5 minutes (> CLAIM_LAPSE_MS) before being killed.
    config.max_ticks = 1_200;
    let ship_start = [500_000.0, 0.0, 0.0];
    let mut game = LeapGame::new(ship_start, [0.0, 0.0, 0.0], 0.0);
    game.rock = Some(([410_000.0, 0.0, 0.0], 60_000.0));
    let stats = json!({"sections": [{"stats": [{"label": "Mass", "value": game.mass_kg}, {"label": "Inertia Modifier", "value": 2.1}]}]});
    game.flyer = crate::exec::combat::helm::flyer(&stats, game.leap_mps);
    game.gun = Some(Gun {
        id: RAILGUN_ID,
        online_s: 0.0,
        cycle_s: 15.0,
        loaded: 4,
        spare: 200,
        damage: 200.0,
        ..Gun::default()
    });
    {
        let mut p = game.printer.borrow_mut();
        p.job_s = Some(2.0);
        p.is_for_emergencies = true;
    }
    // Appear on grid after step 0 finishes (~8 s): hull = 4,600 with 200 dmg per 15 s shot
    // (~23 shots + reloads ~= 400 s > 300 s CLAIM_LAPSE_MS) before dying and dropping a wreck.
    game.later.push((8.0, |g| {
        let pos = add(g.position, [0.0, 14_000.0, 0.0]);
        let mut raider = Npc::player("raider-1", "Raider", 4_242, pos);
        raider.hull = 4_600.0;
        g.npcs.push(raider);
    }));

    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let log_path = dir.join("watch.ndjson");
    let mut options = RunOptions::by(overlay.clone());
    options.log = Some(crate::telemetry::LogSink::spawn(&log_path, "test").unwrap());
    let signals = Arc::clone(&game.signals);
    let (state, rep) = game
        .share(async |mut link| {
            let daemon = async {
                let stack = StackWatch::new(config.stack_file.clone());
                let mut session = Session::begin(
                    &mut link,
                    Some(&config),
                    stack,
                    &options,
                    0,
                    signals,
                    LeaseHeartbeat::new(),
                )
                .await;
                tokio::select! {
                    _ = session.run() => {}
                    _ = stop_rx => {}
                }
                session.state.save().unwrap();
                session.state
            };
            let script = async {
                let mut t = fast_transport(ipc.clone(), "layered-script", ClaimMode::Normal, routine_rights());
                t.poll_interval = Duration::from_millis(500);
                let cfg = ScriptRunConfig { script_id: "layered-script".into(), ..Default::default() };
                let src = r#"
r1 = fly([
    flight(to="point", point=[500200.0, 0.0, 0.0]),
    wait(seconds=10, reason="hold_in_shade", until="timer_elapsed"),
    flight(to="point", point=[500400.0, 0.0, 0.0]),
])
assert r1.done, f"order 1 failed: {r1.state}:{r1.reason}:{r1.text}"
r2 = fly(flight(to="point", point=[500550.0, 0.0, 0.0]))
assert r2.done, f"order 2 after >5m fight failed: {r2.state}:{r2.reason}:{r2.text}"
"#;
                let rep = tokio::time::timeout(Duration::from_secs(1_100), run_script(src, &cfg, &mut t)).await;
                let _ = stop_tx.send(());
                rep
            };
            tokio::join!(daemon, script)
        })
        .await;
    let raw_log = std::fs::read_to_string(&log_path).unwrap_or_default();
    let _ = std::fs::remove_dir_all(&dir);
    let rep = rep
        .unwrap_or_else(|_| {
            let tail: Vec<_> = raw_log.lines().rev().take(25).collect::<Vec<_>>().into_iter().rev().collect();
            panic!(
                "script timed out: time_s={:.1}, shots={}, npcs={:?}, goals={:?}, outcomes={:?}, claim={:?}\ntail:\n{}",
                game.time_s,
                game.gun.as_ref().map_or(0, |g| g.shots.len()),
                game.npcs.iter().map(|n| (n.id, n.hull)).collect::<Vec<_>>(),
                state.goals.iter().map(|g| (&g.id, g.steps_done())).collect::<Vec<_>>(),
                state.order_outcomes,
                state.script_claim,
                tail.join("\n"),
            )
        })
        .unwrap();

    assert!(rep.completed, "layered script must complete cleanly: {rep:?}");
    assert_eq!(rep.outcomes.len(), 2, "expected 2 orders: {:?}", rep.outcomes);
    assert_eq!(rep.outcomes[0].state, OrderState::Done, "interrupted order must resume and finish under same order_id");
    assert_eq!(rep.outcomes[1].state, OrderState::Done, "follow-up order must keep claim after >5m fight");
    assert!(
        game.time_s > (CLAIM_LAPSE_MS as f64 / 1000.0),
        "fight must actually exceed 5-minute CLAIM_LAPSE_MS (elapsed {:.1} s)",
        game.time_s
    );
    assert!(
        game.npcs.iter().any(|n| n.id == "raider-1" && n.hull <= 0.0),
        "P0:opportunistic_attack drill must have engaged and killed the target: {:?}",
        game.npcs.iter().map(|n| (n.id, n.hull)).collect::<Vec<_>>()
    );
    assert!(
        state.completed_missions.iter().any(|k| k.starts_with("bg-print:")),
        "background machine mission must complete alongside script + opportunistic fight: {:?}",
        state.completed_missions
    );
}

#[tokio::test(start_paused = true)]
async fn cancel_order_ends_active_and_background_orders_and_poll_distinguishes_unknown_from_pruned() {
    let (dir, config) = in_folder("script_cancel_and_unknown");
    let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
    let overlay = LocalOverlay::default();
    let mut game = LeapGame::new([0.0, 0.0, 0.0], [500_000.0, 0.0, 0.0], 40.0);
    {
        let mut p = game.printer.borrow_mut();
        p.job_s = Some(60.0);
        p.is_for_emergencies = true;
    }
    // Pre-seed a pruned tombstone in daemon_state.json so Poll can distinguish order_pruned vs order_unknown.
    let state_path = config.status_file.with_file_name("daemon_state.json");
    let mut init_state = ArbiterState { file: Some(state_path), ..Default::default() };
    init_state.pruned_order_ids.insert("old-pruned-order".to_owned());
    init_state.save().unwrap();

    // Put an owner background mission on stack.toml that CancelOrder must never touch.
    let owner_mission = dir.join("owner_wait.json");
    std::fs::write(&owner_mission, r#"[{"do": "craft", "module": "Emergency Printer", "recipe_id": 300, "runs": 1}]"#).unwrap();
    crate::stack::save_stack_file(
        &config.stack_file,
        &crate::stack::StackFile {
            format: 1,
            missions: vec![crate::stack::StackFileEntry {
                assignment_id: None,
                id: "owner-craft".into(),
                priority: 3,
                path: "owner_wait.json".into(),
                params: std::collections::BTreeMap::new(),
            }],
        },
    )
    .unwrap();

    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let daemon = run_daemon_until(&mut game, &config, &overlay, stop_rx);
    let client_side = async {
        // 1. Poll unknown order_id -> reason == "order_unknown" (never "target_gone").
        let r_unk = ipc
            .round_trip(
                "poll-unk",
                ScriptRequest::Poll {
                    script_id: "coord".into(),
                    claim_seq: None,
                    order_id: "never-sent-99".into(),
                },
                Duration::from_secs(10),
            )
            .await
            .unwrap();
        match r_unk {
            ScriptResponse::Outcome { outcome, .. } => {
                assert_eq!(outcome.reason, "order_unknown", "{outcome:?}");
                assert_eq!(outcome.step, -1);
            }
            other => panic!("expected order_unknown outcome, got {other:?}"),
        }

        // 2. Poll pruned order_id -> reason == "order_pruned" (distinct from order_unknown).
        let r_pruned = ipc
            .round_trip(
                "poll-pruned",
                ScriptRequest::Poll {
                    script_id: "coord".into(),
                    claim_seq: None,
                    order_id: "old-pruned-order".into(),
                },
                Duration::from_secs(10),
            )
            .await
            .unwrap();
        match r_pruned {
            ScriptResponse::Outcome { outcome, .. } => {
                assert_eq!(outcome.reason, "order_pruned", "{outcome:?}");
            }
            other => panic!("expected order_pruned outcome, got {other:?}"),
        }

        // 3. Start a long foreground flight order, then cancel it while in progress:
        //    ends promptly with reason "cancelled" (not "owner_stopped"), preserves claim_seq,
        //    and another script cannot cancel it.
        let step_long = crate::step::parse_mission_str(r#"[{"do": "flight", "to": "point", "point": [400000.0, 0.0, 0.0]}]"#).unwrap();
        let fly_resp = ipc
            .round_trip(
                "fly-1",
                ScriptRequest::Fly {
                    script_id: "coord".into(),
                    claim_seq: None,
                    order_id: "ord-fg-1".into(),
                    steps: step_long,
                    requires: Default::default(),
                    when_attacked: None,
                    max_death_chance: None, raider_outlook_s: None, loot_kills: None, max_gear_loss_chance: None,
                    avoid_zones: Vec::new(),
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
                    allow_rights: routine_rights(),
                    mode: ClaimMode::Normal,
                },
                Duration::from_secs(10),
            )
            .await
            .unwrap();
        let ScriptResponse::Accepted { claim_seq: Some(seq), .. } = fly_resp else {
            panic!("expected Accepted with claim_seq, got {fly_resp:?}");
        };
        tokio::time::sleep(Duration::from_secs(2)).await;

        // Another script trying to cancel coord's order gets order_unknown and leaves ord-fg-1 alive.
        let other_cancel = ipc
            .round_trip(
                "other-cancel",
                ScriptRequest::CancelOrder {
                    script_id: "intruder".into(),
                    claim_seq: None,
                    order_id: "ord-fg-1".into(),
                },
                Duration::from_secs(10),
            )
            .await
            .unwrap();
        assert!(
            matches!(other_cancel, ScriptResponse::Outcome { ref outcome, .. } if outcome.reason == "order_unknown"),
            "{other_cancel:?}"
        );

        // Owning script cancels ord-fg-1 while in flight -> ends promptly with "cancelled" and keeps claim_seq.
        let cancel_started = Instant::now();
        let cancelled = ipc
            .round_trip(
                "cancel-1",
                ScriptRequest::CancelOrder {
                    script_id: "coord".into(),
                    claim_seq: Some(seq),
                    order_id: "ord-fg-1".into(),
                },
                Duration::from_secs(10),
            )
            .await
            .unwrap();
        assert!(cancel_started.elapsed() < Duration::from_secs(10));
        match cancelled {
            ScriptResponse::Outcome { outcome, claim_seq } => {
                assert_eq!(outcome.reason, "cancelled", "{outcome:?}");
                assert_eq!(claim_seq, Some(seq), "CancelOrder must keep script claim alive");
            }
            other => panic!("expected cancelled outcome, got {other:?}"),
        }

        // Subsequent Poll returns the stored "cancelled" outcome (never owner_stopped or order_unknown).
        let polled = ipc
            .round_trip(
                "poll-cancelled",
                ScriptRequest::Poll {
                    script_id: "coord".into(),
                    claim_seq: Some(seq),
                    order_id: "ord-fg-1".into(),
                },
                Duration::from_secs(10),
            )
            .await
            .unwrap();
        assert!(
            matches!(polled, ScriptResponse::Outcome { ref outcome, .. } if outcome.reason == "cancelled"),
            "{polled:?}"
        );

        // Script still holds its claim and can immediately fly a new order under the same claim_seq.
        let short_step = crate::step::parse_mission_str(r#"[{"do": "wait", "seconds": 1, "reason": "hold_in_shade", "until": "timer_elapsed"}]"#).unwrap();
        let fly2 = ipc
            .round_trip(
                "fly-2",
                ScriptRequest::Fly {
                    script_id: "coord".into(),
                    claim_seq: Some(seq),
                    order_id: "ord-fg-2".into(),
                    steps: short_step,
                    requires: Default::default(),
                    when_attacked: None,
                    max_death_chance: None, raider_outlook_s: None, loot_kills: None, max_gear_loss_chance: None,
                    avoid_zones: Vec::new(),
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
                    allow_rights: routine_rights(),
                    mode: ClaimMode::Normal,
                },
                Duration::from_secs(10),
            )
            .await
            .unwrap();
        assert!(
            matches!(fly2, ScriptResponse::Accepted { claim_seq: Some(s), .. } if s == seq),
            "script must keep claim after CancelOrder: {fly2:?}"
        );

        // Owner's stacked mission cannot be cancelled by script CancelOrder.
        let owner_cancel = ipc
            .round_trip(
                "cancel-owner",
                ScriptRequest::CancelOrder {
                    script_id: "coord".into(),
                    claim_seq: Some(seq),
                    order_id: "owner-craft".into(),
                },
                Duration::from_secs(10),
            )
            .await
            .unwrap();
        assert!(
            matches!(owner_cancel, ScriptResponse::Outcome { ref outcome, .. } if outcome.reason == "order_unknown"),
            "{owner_cancel:?}"
        );

        let _ = stop_tx.send(());
    };
    let (state, ()) = tokio::join!(daemon, client_side);
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        state.goals.iter().any(|g| g.id == "owner-craft")
            || state.completed_missions.iter().any(|k| k.starts_with("owner-craft:")),
        "owner mission must remain untouched by script CancelOrder"
    );
}

#[tokio::test(start_paused = true)]
async fn owner_takeover_sets_owner_held_visible_in_see_ship_until_explicit_hand_back() {
    let (dir, config) = in_folder("script_owner_held");
    let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
    let overlay = LocalOverlay::default();
    let mut game = LeapGame::new([0.0, 0.0, 0.0], [500_000.0, 0.0, 0.0], 40.0);
    let (stop_tx, stop_rx) = oneshot::channel::<()>();

    let daemon = run_daemon_until(&mut game, &config, &overlay, stop_rx);
    let client_side = async {
        // 1. Initially owner_held == false in see("ship").
        let seen0 = ipc
            .round_trip("see-0", ScriptRequest::See { what: "ship".into() }, Duration::from_secs(10))
            .await
            .unwrap();
        let ScriptResponse::Seen { data: d0 } = seen0 else { panic!("{seen0:?}") };
        assert_eq!(d0["owner_held"], false);
        assert!(d0["owner_held_reason"].is_null());

        // 2. Owner stacks a foreground mission -> sets owner_held == true, visible in see("ship"),
        //    and refuses script foreground Fly with owner_stopped even after the owner mission
        //    finishes and time passes (no timeout clear!).
        put_on_stack(&dir, r#"[{"do": "flight", "to": "point", "point": [100.0, 0.0, 0.0]}]"#);
        tokio::time::sleep(Duration::from_secs(5)).await;
        let seen1 = ipc
            .round_trip("see-1", ScriptRequest::See { what: "ship".into() }, Duration::from_secs(10))
            .await
            .unwrap();
        let ScriptResponse::Seen { data: d1 } = seen1 else { panic!("{seen1:?}") };
        assert_eq!(d1["owner_held"], true, "owner foreground stack mission must set owner_held: {d1}");
        assert!(d1["owner_held_reason"].as_str().is_some());

        // Waiting 10 minutes at rest must NOT clear owner_held.
        tokio::time::sleep(Duration::from_secs(600)).await;
        let refused = ipc
            .round_trip(
                "fly-while-held",
                ScriptRequest::Fly {
                    script_id: "coord".into(),
                    claim_seq: None,
                    order_id: "ord-held-1".into(),
                    steps: crate::step::parse_mission_str(r#"[{"do": "flight", "to": "point", "point": [200.0, 0.0, 0.0]}]"#).unwrap(),
                    requires: Default::default(),
                    when_attacked: None,
                    max_death_chance: None, raider_outlook_s: None, loot_kills: None, max_gear_loss_chance: None,
                    avoid_zones: Vec::new(),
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
                    allow_rights: routine_rights(),
                    mode: ClaimMode::Normal,
                },
                Duration::from_secs(10),
            )
            .await
            .unwrap();
        assert!(
            matches!(refused, ScriptResponse::Outcome { ref outcome, .. } if outcome.reason == "owner_stopped"),
            "must refuse foreground script order with owner_stopped while owner_held: {refused:?}"
        );
        if let ScriptResponse::Outcome { ref outcome, .. } = refused {
            assert!(
                outcome.text.contains("click Hand Back to Fleet in ghub, or run gmind daemon hand-back"),
                "session refusal must name ghub button and command: {}",
                outcome.text
            );
        }

        // Repeating wreck_round is also a ship-moving order and must be refused while owner_held.
        let refused_round = ipc
            .round_trip(
                "fly-round-while-held",
                ScriptRequest::Fly {
                    script_id: "coord".into(),
                    claim_seq: None,
                    order_id: "ord-held-round".into(),
                    steps: crate::step::parse_mission_str(r#"[{"do": "wreck_round", "repeat": true}]"#).unwrap(),
                    requires: Default::default(),
                    when_attacked: None,
                    max_death_chance: None, raider_outlook_s: None, loot_kills: None, max_gear_loss_chance: None,
                    avoid_zones: Vec::new(),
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
                    allow_rights: routine_rights(),
                    mode: ClaimMode::Normal,
                },
                Duration::from_secs(10),
            )
            .await
            .unwrap();
        assert!(
            matches!(refused_round, ScriptResponse::Outcome { ref outcome, .. } if outcome.reason == "owner_stopped"),
            "must refuse repeating wreck_round with owner_stopped while owner_held: {refused_round:?}"
        );

        // 3. Explicit owner hand-back clears owner_held -> see("ship") reports false and scripts
        //    can fly again.
        crate::daemon::write_hand_back_request(&config.control_file, "owner done flying").unwrap();
        tokio::time::sleep(Duration::from_secs(2)).await;
        let seen2 = ipc
            .round_trip("see-2", ScriptRequest::See { what: "ship".into() }, Duration::from_secs(10))
            .await
            .unwrap();
        let ScriptResponse::Seen { data: d2 } = seen2 else { panic!("{seen2:?}") };
        assert_eq!(d2["owner_held"], false, "explicit hand-back must clear owner_held: {d2}");
        assert!(d2["owner_held_reason"].is_null());

        let accepted = ipc
            .round_trip(
                "fly-after-handback",
                ScriptRequest::Fly {
                    script_id: "coord".into(),
                    claim_seq: None,
                    order_id: "ord-after-hb".into(),
                    steps: crate::step::parse_mission_str(r#"[{"do": "flight", "to": "point", "point": [5000.0, 0.0, 0.0]}]"#).unwrap(),
                    requires: Default::default(),
                    when_attacked: None,
                    max_death_chance: None, raider_outlook_s: None, loot_kills: None, max_gear_loss_chance: None,
                    avoid_zones: Vec::new(),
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
                    allow_rights: routine_rights(),
                    mode: ClaimMode::Normal,
                },
                Duration::from_secs(10),
            )
            .await
            .unwrap();
        assert!(
            matches!(accepted, ScriptResponse::Accepted { .. }),
            "script must fly cleanly after explicit owner hand-back: {accepted:?}"
        );

        // 4. Stopping the daemon explicitly marks owner_held and ends the active script order
        //    with owner_stopped (persisted across restarts until hand-back).
        write_stop_request(&config.control_file, "owner manual stop").unwrap();
        tokio::time::sleep(Duration::from_secs(5)).await;
        let _ = stop_tx.send(());
    };
    let (state, ()) = tokio::join!(daemon, client_side);
    let _ = std::fs::remove_dir_all(&dir);
    assert!(state.owner_held, "daemon stop must persist owner_held=true");
    assert!(
        state
            .owner_held_reason
            .as_deref()
            .is_some_and(|r| r.contains("daemon_stopped")),
        "owner_held_reason should mention daemon_stopped: {:?}",
        state.owner_held_reason
    );
    assert_eq!(
        state.order_outcomes.get("ord-after-hb").map(|o| o.reason.as_str()),
        Some("owner_stopped"),
        "active script order must end with owner_stopped on daemon stop: {:?}",
        state.order_outcomes
    );
}

#[tokio::test(start_paused = true)]
async fn owner_held_refusal_messages_name_ghub_button_and_command() {
    const EXPECTED: &str = "click Hand Back to Fleet in ghub, or run gmind daemon hand-back";
    let (dir, config) = in_folder("owner_held_refusal_text");
    let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
    let steps = crate::step::parse_mission_str(
        r#"[{"do": "flight", "to": "point", "point": [200.0, 0.0, 0.0]}]"#,
    )
    .unwrap();
    let mk_fly = |order_id: &str| ScriptRequest::Fly {
        script_id: "coord".into(),
        claim_seq: None,
        order_id: order_id.into(),
        steps: steps.clone(),
        requires: Default::default(),
        when_attacked: None,
        max_death_chance: None, raider_outlook_s: None, loot_kills: None, max_gear_loss_chance: None,
        avoid_zones: Vec::new(),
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
        allow_rights: routine_rights(),
        mode: ClaimMode::Normal,
    };

    // 1. Session path (`session.rs` `service_script_ipc`).
    let mut game = LeapGame::new([0.0, 0.0, 0.0], [500_000.0, 0.0, 0.0], 0.0);
    let overlay = LocalOverlay::default();
    let mut session = begin(&mut game, &config, &overlay).await;
    session.state.set_owner_held("flown_by_hand");
    let tick = session.observe().await.unwrap().expect("tick");
    let req_path_session = ipc.request_path("req-session");
    let resp_path_session = ipc.response_path("req-session");
    std::fs::create_dir_all(req_path_session.parent().unwrap()).unwrap();
    std::fs::write(
        &req_path_session,
        serde_json::to_vec(&crate::script_ipc::IpcEnvelope {
            req_id: "req-session".into(),
            sent_ms: 100,
            request: mk_fly("ord-session-held"),
        })
        .unwrap(),
    )
    .unwrap();
    session.service_script_ipc(&tick.world).await;
    let session_resp: ScriptResponse =
        serde_json::from_slice(&std::fs::read(&resp_path_session).unwrap()).unwrap();
    let ScriptResponse::Outcome { outcome: session_out, .. } = session_resp else {
        panic!("expected Outcome from session path, got {session_resp:?}");
    };
    assert_eq!(session_out.reason, "owner_stopped");
    assert!(
        session_out.text.contains(EXPECTED),
        "session refusal text must include `{EXPECTED}`, got: {}",
        session_out.text
    );

    // 2. Beside/machines path (`machines.rs` `service_beside_script_ipc`).
    let mut state = ArbiterState::default();
    state.set_owner_held("flown_by_hand");
    let mut failures = HashMap::new();
    let req_path_machines = ipc.request_path("req-machines");
    let resp_path_machines = ipc.response_path("req-machines");
    std::fs::write(
        &req_path_machines,
        serde_json::to_vec(&crate::script_ipc::IpcEnvelope {
            req_id: "req-machines".into(),
            sent_ms: 100,
            request: mk_fly("ord-machines-held"),
        })
        .unwrap(),
    )
    .unwrap();
    let changed = crate::machines::service_beside_script_ipc(
        &ipc,
        &mut state,
        &mut failures,
        None,
        None,
        None,
        None,
    );
    assert!(changed, "machines refusal must record outcome and mark state dirty");
    let machines_resp: ScriptResponse =
        serde_json::from_slice(&std::fs::read(&resp_path_machines).unwrap()).unwrap();
    let ScriptResponse::Outcome { outcome: machines_out, .. } = machines_resp else {
        panic!("expected Outcome from machines path, got {machines_resp:?}");
    };
    assert_eq!(machines_out.reason, "owner_stopped");
    assert!(
        machines_out.text.contains(EXPECTED),
        "machines refusal text must include `{EXPECTED}`, got: {}",
        machines_out.text
    );
    assert_eq!(session_out.text, machines_out.text);

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn focused_window_during_leap_or_guided_flight_does_not_latch_owner_held() {
    let overlay = LocalOverlay::default();

    // 1. Focused window during an active guided flight must NOT latch owner_held.
    let (dir1, mut cfg1) = in_folder("script_focus_guided");
    cfg1.max_ticks = 3;
    let mut game1 = LeapGame::new([0.0, 0.0, 0.0], [500_000.0, 0.0, 0.0], 0.0);
    game1.in_front = Some(true);
    let _ = game1
        .call("fly_to", json!({"ball_id": 0, "x": 50_000.0, "y": 0.0, "z": 0.0, "distance": 50.0, "go_around": false}))
        .await;
    let mut session1 = begin(&mut game1, &cfg1, &overlay).await;
    let _ = session1.run().await;
    assert!(
        !session1.state.owner_held,
        "focused window during active guided flight must not latch owner_held: {:?}",
        session1.state.owner_held_reason
    );
    let _ = std::fs::remove_dir_all(&dir1);

    // 2. Focused window while leaping (max_speed > LEAPING_MPS) must NOT latch owner_held.
    let (dir2, mut cfg2) = in_folder("script_focus_leap");
    cfg2.max_ticks = 3;
    let mut game2 = LeapGame::new([0.0, 0.0, 0.0], [500_000.0, 0.0, 0.0], 0.0);
    game2.in_front = Some(true);
    game2.cruise_mps = 3_000.0;
    game2.throttle = 1.0;
    let mut session2 = begin(&mut game2, &cfg2, &overlay).await;
    let _ = session2.run().await;
    assert!(
        !session2.state.owner_held,
        "focused window during a Leap must not latch owner_held: {:?}",
        session2.state.owner_held_reason
    );
    let _ = std::fs::remove_dir_all(&dir2);

    // 3. Focused window with manual open throttle (no guided flight, sublight) DOES latch owner_held.
    let (dir3, mut cfg3) = in_folder("script_focus_manual");
    cfg3.max_ticks = 3;
    let mut game3 = LeapGame::new([0.0, 0.0, 0.0], [500_000.0, 0.0, 0.0], 0.0);
    game3.in_front = Some(true);
    game3.throttle = 0.5;
    let mut session3 = begin(&mut game3, &cfg3, &overlay).await;
    let _ = session3.run().await;
    assert!(session3.state.owner_held, "manual open throttle in focused window must latch owner_held");
    assert_eq!(session3.state.owner_held_reason.as_deref(), Some("flown_by_hand"));
    let _ = std::fs::remove_dir_all(&dir3);
}

#[tokio::test]
async fn beside_script_ipc_answers_see_ship_and_heartbeat_and_thermal_pause_resumes_with_progress() {
    use crate::machines::service_beside_script_ipc;
    use crate::script_ipc::{ScriptClaim, ScriptIpcPaths, ScriptRequest, ScriptResponse};

    // 1. service_beside_script_ipc answers See("ship"), Heartbeat, Poll, Release, CancelOrder,
    //    and Fly while a step or escape is active, leaving live-RPC requests like See("hold") for
    //    the main arbiter tick.
    let dir = tempfile::tempdir().unwrap();
    let ipc = ScriptIpcPaths::from_daemon_dir(dir.path());
    ipc.ensure_dirs().unwrap();
    let mut state = ArbiterState {
        claim_epoch: 4,
        script_claim: Some(ScriptClaim {
            script_id: "s-live".into(),
            claim_seq: 4,
            last_seen_ms: now_ms(),
            has_active_order: false,
        }),
        ..Default::default()
    };
    let mut failures = HashMap::new();
    let ship_snap = json!({
        "solar_system_id": 42,
        "speed": 45.0,
        "escaping": true,
        "mode": "Escape",
    });

    let write_req = |id: &str, req: ScriptRequest| {
        let env = crate::script_ipc::IpcEnvelope {
            req_id: id.into(),
            sent_ms: 100,
            request: req,
        };
        std::fs::write(ipc.request_path(id), serde_json::to_vec(&env).unwrap()).unwrap();
    };
    write_req("r-see", ScriptRequest::See { what: "ship".into() });
    write_req("r-see-hold", ScriptRequest::See { what: "hold".into() });
    write_req("r-hb", ScriptRequest::Heartbeat { script_id: "s-live".into(), claim_seq: Some(4), sleep: None });
    write_req(
        "r-fly",
        ScriptRequest::Fly {
            script_id: "s-live".into(),
            claim_seq: Some(4),
            order_id: "ord-1".into(),
            steps: crate::step::parse_mission_str(r#"[{"do": "look"}]"#).unwrap(),
            requires: Default::default(),
            when_attacked: None,
            max_death_chance: None, raider_outlook_s: None, loot_kills: None, max_gear_loss_chance: None,
            avoid_zones: vec![],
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
            allow_rights: vec![],
            mode: crate::script_ipc::ClaimMode::Normal,
        },
    );

    service_beside_script_ipc(
        &ipc,
        &mut state,
        &mut failures,
        Some(&ship_snap),
        None,
        Some(&RunOptions::default()),
        None,
    );

    let see_resp: ScriptResponse =
        serde_json::from_str(&std::fs::read_to_string(ipc.response_path("r-see")).unwrap()).unwrap();
    match see_resp {
        ScriptResponse::Seen { data } => {
            assert_eq!(data["escaping"], json!(true));
            assert_eq!(data["mode"], json!("Escape"));
        }
        other => panic!("expected Seen response, got {other:?}"),
    }
    let hb_resp: ScriptResponse =
        serde_json::from_str(&std::fs::read_to_string(ipc.response_path("r-hb")).unwrap()).unwrap();
    assert!(matches!(hb_resp, ScriptResponse::HeartbeatOk { claim_seq: Some(4) }));
    let fly_resp: ScriptResponse =
        serde_json::from_str(&std::fs::read_to_string(ipc.response_path("r-fly")).unwrap()).unwrap();
    assert!(
        matches!(fly_resp, ScriptResponse::Accepted { ref order_id, .. } if order_id == "ord-1"),
        "Fly must be accepted immediately during beside servicing to avoid 15 s IPC timeouts, got {fly_resp:?}"
    );
    assert!(
        state.goals.iter().any(|g| g.order_id.as_deref() == Some("ord-1")),
        "accepted Fly must be queued in daemon state"
    );
    assert!(
        ipc.request_path("r-see-hold").exists(),
        "live-RPC See(hold) must stay queued for main arbiter tick"
    );
    drop(dir);

    // 2. Thermal safety preemptions (reached warning margin) under auto_escape do NOT fail a goal
    //    after MAX_GOAL_CONSECUTIVE_FAILURES when the ship makes >= 500 m progress between pauses,
    //    but still fail cleanly once stuck at the same spot (< 500 m) for MAX_GOAL_CONSECUTIVE_FAILURES.
    let (dir2, mut cfg) = in_folder("thermal_pause_progress");
    cfg.max_ticks = 1;
    let overlay = LocalOverlay::default();
    let mut game = LeapGame::new([0.0, 0.0, 0.0], [500_000.0, 0.0, 0.0], 0.0);
    let mut session = begin(&mut game, &cfg, &overlay).await;
    session.options.auto_escape = true;
    let steps = crate::step::parse_mission_str(r#"[{"do": "flight", "to": "outside"}]"#).unwrap();
    let goal = crate::arbiter::mission_to_active_goal(
        "creche-thermal-goal",
        3,
        "sha-thermal",
        &steps,
    )
    .unwrap();
    session.state.goals.push(goal);

    let err = "aborted while flying a route: internal temperature 450.7 K reached warning margin (50.0 K below overheat 500.0 K) in sunlight";
    let mut world = session.observe().await.unwrap().unwrap().world;
    // 5 thermal pauses while advancing 1,000 m each time -> goal stays alive.
    for i in 0..5u32 {
        world.snap.position = Some([f64::from(i) * 1_000.0, 0.0, 0.0]);
        session.fail_goal("creche-thermal-goal", err, 1_000 + u64::from(i), &world);
        assert!(
            session.state.goals.iter().any(|g| g.id == "creche-thermal-goal"),
            "goal making >= 500 m progress between thermal pauses must stay alive on pause {i}"
        );
    }
    // 4 consecutive thermal pauses at the exact same spot -> fails cleanly on the 4th.
    world.snap.position = Some([5_000.0, 0.0, 0.0]);
    for _ in 0..MAX_GOAL_CONSECUTIVE_FAILURES {
        session.fail_goal("creche-thermal-goal", err, 2_000, &world);
    }
    assert!(
        !session.state.goals.iter().any(|g| g.id == "creche-thermal-goal"),
        "goal stuck at the exact same spot for MAX_GOAL_CONSECUTIVE_FAILURES thermal pauses must fail"
    );
    let _ = std::fs::remove_dir_all(&dir2);
}

#[tokio::test(start_paused = true)]
async fn script_learns_ship_lost_cancels_order_and_never_runs_on_respawned_hull() {
    use crate::script_ipc::{OrderState, ScriptClaim, ScriptRequest, ScriptResponse};

    let (dir, mut cfg) = in_folder("script_ship_lost");
    cfg.max_ticks = 1;
    let ipc = ScriptIpcPaths::from_status_file(&cfg.status_file);
    let overlay = LocalOverlay::default();
    let mut game = LeapGame::new([0.0, 0.0, 0.0], [500_000.0, 0.0, 0.0], 0.0);
    game.mock.set_default(
        "get_ship_state",
        json!({
            "in_space": true,
            "ball_id": "ship-hull-1001",
            "ship_item_id": 1001,
            "solar_system_id": 42001,
            "position": [0.0, 0.0, 0.0],
            "velocity": [0.0, 0.0, 0.0],
            "speed": 0.0,
            "max_speed": 45.0,
            "fuel": 100.0,
            "fuel_capacity": 200.0,
        }),
    );

    let mut session = begin(&mut game, &cfg, &overlay).await;
    // Active script holds the claim and has a foreground order queued.
    let steps = crate::step::parse_mission_str(r#"[{"do": "flight", "to": "point", "point": [4000.0, 0.0, 0.0]}]"#).unwrap();
    let mut goal = crate::arbiter::mission_to_active_goal("scr-1:1", 2, "sha-dead", &steps).unwrap();
    goal.order_id = Some("scr-1:1".to_owned());
    goal.script_id = Some("scr-1".to_owned());
    session.state.goals.push(goal);
    session.state.script_claim = Some(ScriptClaim {
        script_id: "scr-1".to_owned(),
        claim_seq: 1,
        last_seen_ms: now_ms(),
        has_active_order: true,
    });
    session.last_live_ship_item_id = Some(1001);
    let _ = session.client.try_claim(DAEMON_CONTROLLER_ID, DAEMON_LEASE_TTL_S).await;
    assert!(session.client.holds_lease());

    // Queue Poll, See("ship"), Heartbeat (from sleeping script), and a new Fly while the ship dies.
    ipc.ensure_dirs().unwrap();
    let write_req = |id: &str, req: ScriptRequest| {
        let env = crate::script_ipc::IpcEnvelope {
            req_id: id.into(),
            sent_ms: 100,
            request: req,
        };
        std::fs::write(ipc.request_path(id), serde_json::to_vec(&env).unwrap()).unwrap();
    };
    write_req(
        "r-poll",
        ScriptRequest::Poll {
            script_id: "scr-1".to_owned(),
            claim_seq: Some(1),
            order_id: "scr-1:1".to_owned(),
        },
    );
    write_req("r-see", ScriptRequest::See { what: "ship".to_owned() });
    write_req(
        "r-hb",
        ScriptRequest::Heartbeat {
            script_id: "scr-1".to_owned(),
            claim_seq: Some(1),
            sleep: None,
        },
    );
    write_req(
        "r-fly2",
        ScriptRequest::Fly {
            script_id: "scr-1".to_owned(),
            claim_seq: Some(1),
            order_id: "scr-1:2".to_owned(),
            steps: steps.clone(),
            requires: Default::default(),
            when_attacked: None,
            max_death_chance: None, raider_outlook_s: None, loot_kills: None, max_gear_loss_chance: None,
            avoid_zones: vec![],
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
            allow_rights: vec![],
            mode: crate::script_ipc::ClaimMode::Normal,
        },
    );

    // Game transitions to choosing_location (no Emergency Shell so daemon enters auto_respawn_wait).
    session.client.mock.set_default(
        "get_respawn_state",
        json!({
            "phase": "choosing_location",
            "locations": [{
                "title": "Test Creche",
                "method": "new_hull",
                "solar_system_id": 42001,
                "solar_system_name": "TestSys",
                "spawn_index": 0,
                "method_index": 0,
                "available": true,
            }]
        }),
    );
    assert!(
        session
            .auto_respawn
            .handle_respawn_or_char_select(
                session.client,
                None,
                None,
                false,
                &session.options,
            )
            .await
    );
    session.enter_auto_respawn_wait().await;

    // 1. Lease and claim released so external respawn_at is never blocked.
    assert!(!session.client.holds_lease(), "lease must be released during auto_respawn_wait");
    assert!(session.state.script_claim.is_none(), "dead ship claim must be cleared");
    assert!(session.state.goals.is_empty(), "dead ship goals must be cancelled");

    // 2. Poll returns terminal failed outcome with reason == "ship_lost".
    let poll_resp: ScriptResponse =
        serde_json::from_str(&std::fs::read_to_string(ipc.response_path("r-poll")).unwrap()).unwrap();
    match poll_resp {
        ScriptResponse::Outcome { outcome, claim_seq } => {
            assert_eq!(outcome.state, OrderState::Failed);
            assert_eq!(outcome.reason, "ship_lost");
            assert_eq!(claim_seq, None);
        }
        other => panic!("expected ship_lost Outcome for Poll, got {other:?}"),
    }

    // 3. see("ship") exposes ship_lost: true and respawn_phase: "choosing_location" (distinct from docked).
    let see_resp: ScriptResponse =
        serde_json::from_str(&std::fs::read_to_string(ipc.response_path("r-see")).unwrap()).unwrap();
    match see_resp {
        ScriptResponse::Seen { data } => {
            assert_eq!(data["in_space"], json!(false));
            assert_eq!(data["docked"], json!(false));
            assert_eq!(data["ship_lost"], json!(true));
            assert_eq!(data["respawn_phase"], json!("choosing_location"));
        }
        other => panic!("expected Seen response, got {other:?}"),
    }

    // 4. Sleeping script heartbeat gets evicted cleanly with ship_lost, and new Fly is refused immediately.
    let hb_resp: ScriptResponse =
        serde_json::from_str(&std::fs::read_to_string(ipc.response_path("r-hb")).unwrap()).unwrap();
    match hb_resp {
        ScriptResponse::Evicted { reason } => {
            assert!(reason.contains("ship_lost"), "expected ship_lost eviction, got {reason}");
        }
        other => panic!("expected Evicted for dead-ship heartbeat, got {other:?}"),
    }
    let fly2_resp: ScriptResponse =
        serde_json::from_str(&std::fs::read_to_string(ipc.response_path("r-fly2")).unwrap()).unwrap();
    match fly2_resp {
        ScriptResponse::Outcome { outcome, .. } => {
            assert_eq!(outcome.state, OrderState::Refused);
            assert_eq!(outcome.reason, "ship_lost");
        }
        other => panic!("expected refused ship_lost Outcome for Fly while dead, got {other:?}"),
    }

    // 5. After external respawn into a new hull (ship_item_id: 2002), the dead ship's order is NOT
    //    carried on, and see("ship") flips back to ship_lost: false, respawn_phase: null.
    session.client.mock.set_default("get_respawn_state", json!({"phase": "none"}));
    session.client.mock.set_default(
        "get_ship_state",
        json!({
            "in_space": true,
            "ball_id": "ship-hull-2002",
            "ship_item_id": 2002,
            "solar_system_id": 42001,
            "position": [10.0, 0.0, 0.0],
            "velocity": [0.0, 0.0, 0.0],
            "speed": 0.0,
            "max_speed": 45.0,
            "fuel": 100.0,
            "fuel_capacity": 200.0,
        }),
    );
    let live_tick = session.observe().await.unwrap().expect("live tick after respawn");
    assert!(session.state.goals.is_empty(), "respawned hull must never inherit dead ship's order");
    let live_ship = session.build_script_see_ship(&live_tick.world);
    assert_eq!(live_ship["flight_step"], json!(true));
    assert_eq!(live_ship["in_space"], json!(true));
    assert_eq!(live_ship["ship_lost"], json!(false));
    assert_eq!(live_ship["respawn_phase"], Value::Null);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn see_ship_refreshes_leap_speed_immediately_after_install_or_online() {
    use crate::script_ipc::ScriptResponse;

    let (dir, config) = in_folder("see_ship_refresh_leap");
    let mut game = LeapGame::new([0.0, 0.0, 0.0], [500_000.0, 0.0, 0.0], 0.0);
    game.mock.set_default("list_modules", json!({"modules": []}));

    let overlay = LocalOverlay::default();
    let mut session = begin(&mut game, &config, &overlay).await;
    let tick = session.observe().await.unwrap().expect("initial tick");

    let before = match session.answer_script_see("ship", &tick.world).await {
        ScriptResponse::Seen { data } => data,
        other => panic!("expected Seen, got {other:?}"),
    };
    assert_eq!(before["has_online_leap"], json!(false));
    assert_eq!(before["leap_max_speed_mps"], json!(0.0));

    // Now the game has a Leap + Booster online, and a SetModuleOnline step finishes.
    session.client.mock.set_default(
        "list_modules",
        json!({"modules": [
            {"module_id": 10, "type_name": "Leap", "online": true},
            {"module_id": 11, "type_name": "Leap Twin Booster", "online": true},
        ]}),
    );
    let win = CommandProposal {
        priority: 2,
        goal_id: "fit-leap".into(),
        resource: ResourceSlot::ShipSystem,
        command: ShipCommand::ExecuteStep {
            step: Box::new(Step::SetModuleOnline {
                module: crate::step::ModuleTarget::ByName("Leap".into()),
                online: true,
            }),
            known_wrecks: Vec::new(),
            drill_reach_m: None,
            drill_standoff_m: None,
            has_following_drill: false,
            next_drill_pilot: None,
        },
        reason: "online leap".into(),
    };
    session.book_success(&win, &json!({"ok": true}), 1000, &tick.world).await;

    // Immediately calling see("ship") without waiting 30 s must refresh list_modules and report the Leap.
    let after = match session.answer_script_see("ship", &tick.world).await {
        ScriptResponse::Seen { data } => data,
        other => panic!("expected Seen, got {other:?}"),
    };
    assert_eq!(after["has_online_leap"], json!(true));
    assert!(
        after["leap_max_speed_mps"].as_f64().unwrap_or(0.0) > 0.0,
        "expected non-zero leap_max_speed_mps right after set_module_online, got {after}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn cancel_order_aborts_plotted_cast_and_holds_pending_cast_goes_on_until_transit_lands() {
    use crate::script_ipc::{OrderState, ScriptRequest, ScriptResponse};

    // Case A: plotted (abortable) cast -> CancelOrder calls cast_abort and answers Outcome cancelled immediately.
    let (dir, config) = in_folder("cancel_order_plotted_cast");
    let mut game = LeapGame::new([0.0, 0.0, 0.0], [500_000.0, 0.0, 0.0], 0.0);
    game.fit_cast_gear();
    let far = [200_000_000.0, 0.0, 0.0];
    game.call(
        "cast_plot",
        json!({"target_id": 0, "x": far[0], "y": far[1], "z": far[2], "distance": 200_000_000.0}),
    )
    .await
    .unwrap();
    let overlay = LocalOverlay::default();
    let mut session = begin(&mut game, &config, &overlay).await;
    let tick = session.observe().await.unwrap().expect("tick");
    let steps = crate::step::parse_mission_str(
        r#"[{"do": "cast", "point": [200000000.0, 0.0, 0.0]}]"#,
    )
    .unwrap();
    let (fly_resp, _) = session
        .handle_script_request(
            ScriptRequest::Fly {
                script_id: "coord-1".into(),
                claim_seq: None,
                order_id: "ord-plotted".into(),
                steps: steps.clone(),
                requires: Default::default(),
                when_attacked: None,
                max_death_chance: None, raider_outlook_s: None, loot_kills: None, max_gear_loss_chance: None,
                avoid_zones: vec![],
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
                allow_rights: vec![],
                mode: crate::script_ipc::ClaimMode::Normal,
            },
            &tick.world,
        )
        .await;
    assert!(matches!(fly_resp, ScriptResponse::Accepted { .. }), "{fly_resp:?}");
    session.state.own_cast_active = true;

    let (cancel_resp, _) = session
        .handle_script_request(
            ScriptRequest::CancelOrder {
                script_id: "coord-1".into(),
                claim_seq: Some(1),
                order_id: "ord-plotted".into(),
            },
            &tick.world,
        )
        .await;
    match cancel_resp {
        ScriptResponse::Outcome { outcome, .. } => {
            assert_eq!(outcome.state, OrderState::Refused);
            assert_eq!(outcome.reason, "cancelled");
        }
        other => panic!("abortable plotted cast should cancel immediately, got {other:?}"),
    }
    assert!(!session.state.own_cast_active);
    assert!(session.client.aborts >= 1, "expected cast_abort on plotted cast");
    let _ = std::fs::remove_dir_all(&dir);

    // Case B: committed in-transit cast (cast_abort refused) -> CancelOrder answers Pending
    // with reason == "cast_goes_on", Poll keeps reporting Pending cast_goes_on while cast flies,
    // and clear_orphan_cast completes the order as Outcome cancelled once the ship lands.
    let (dir2, config2) = in_folder("cancel_order_transit_cast");
    let mut transit = LeapGame::new([0.0, 0.0, 0.0], [500_000.0, 0.0, 0.0], 0.0);
    transit.fit_cast_gear();
    transit
        .call(
            "cast_plot",
            json!({"target_id": 0, "x": far[0], "y": far[1], "z": far[2], "distance": 200_000_000.0}),
        )
        .await
        .unwrap();
    transit.pass(4.0).await;
    let committed = transit.call("cast_commit", json!({})).await.unwrap();
    let charge_s = committed["charge_s"].as_f64().unwrap_or(8.0);
    transit.pass(charge_s + 0.5).await;

    let mut session2 = begin(&mut transit, &config2, &overlay).await;
    let tick2 = session2.observe().await.unwrap().expect("tick2");
    let (fly2, _) = session2
        .handle_script_request(
            ScriptRequest::Fly {
                script_id: "coord-2".into(),
                claim_seq: None,
                order_id: "ord-transit".into(),
                steps,
                requires: Default::default(),
                when_attacked: None,
                max_death_chance: None, raider_outlook_s: None, loot_kills: None, max_gear_loss_chance: None,
                avoid_zones: vec![],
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
                allow_rights: vec![],
                mode: crate::script_ipc::ClaimMode::Normal,
            },
            &tick2.world,
        )
        .await;
    assert!(matches!(fly2, ScriptResponse::Accepted { .. }), "{fly2:?}");
    session2.state.own_cast_active = true;

    let (cancel2, _) = session2
        .handle_script_request(
            ScriptRequest::CancelOrder {
                script_id: "coord-2".into(),
                claim_seq: Some(1),
                order_id: "ord-transit".into(),
            },
            &tick2.world,
        )
        .await;
    match cancel2 {
        ScriptResponse::Pending { order_id, reason, .. } => {
            assert_eq!(order_id, "ord-transit");
            assert_eq!(reason.as_deref(), Some("cast_goes_on"));
        }
        other => panic!("committed cast must stay Pending cast_goes_on, got {other:?}"),
    }
    let (poll_mid, _) = session2
        .handle_script_request(
            ScriptRequest::Poll {
                script_id: "coord-2".into(),
                claim_seq: Some(1),
                order_id: "ord-transit".into(),
            },
            &tick2.world,
        )
        .await;
    match poll_mid {
        ScriptResponse::Pending { order_id, reason, .. } => {
            assert_eq!(order_id, "ord-transit");
            assert_eq!(reason.as_deref(), Some("cast_goes_on"));
        }
        other => panic!("Poll during in-transit cast must report Pending cast_goes_on, got {other:?}"),
    }
    // While cast is still in transit, clear_orphan_cast holds steps and keeps the order pending.
    let mut tick_hold = session2.observe().await.unwrap().expect("tick_hold");
    assert!(session2.clear_orphan_cast(&mut tick_hold).await);
    assert!(session2.state.goals.iter().any(|g| g.id == "ord-transit" && g.cancelling));

    // Advance past cast landing -> clear_orphan_cast clears own_cast_active and finishes the order as cancelled.
    session2.client.pass(30.0).await;
    let mut tick_landed = session2.observe().await.unwrap().expect("tick_landed");
    assert!(!session2.clear_orphan_cast(&mut tick_landed).await);
    assert!(!session2.state.own_cast_active);
    let (poll_done, _) = session2
        .handle_script_request(
            ScriptRequest::Poll {
                script_id: "coord-2".into(),
                claim_seq: Some(1),
                order_id: "ord-transit".into(),
            },
            &tick_landed.world,
        )
        .await;
    match poll_done {
        ScriptResponse::Outcome { outcome, .. } => {
            assert_eq!(outcome.state, OrderState::Refused);
            assert_eq!(outcome.reason, "cancelled");
        }
        other => panic!("Poll after landing must return Cancelled Outcome, got {other:?}"),
    }
    let _ = std::fs::remove_dir_all(&dir2);
}

#[tokio::test]
async fn auto_update_and_swap_run_during_auto_respawn_wait_and_report_status_fields() {
    use crate::daemon::{
        AutoUpdateConfig, AutoUpdateFetcher, DaemonStatus, SWAP_RELAUNCH_EXIT_CODE,
        StagedAutoUpdate, save_auto_update, write_swap_request_full,
    };

    let (dir, mut config) = in_folder("auto_update_during_respawn_wait");
    config.tick_interval = Duration::from_millis(50);
    save_auto_update(
        &config.status_file,
        &AutoUpdateConfig {
            enabled: true,
            no_relaunch: true,
            interval_s: 30,
            ..AutoUpdateConfig::default()
        },
    )
    .unwrap();
    let stage_dir = dir.join("stage_edge");
    std::fs::create_dir_all(&stage_dir).unwrap();
    let staged_exe = stage_dir.join("gmind_staged");
    std::fs::write(&staged_exe, b"fake-binary").unwrap();
    let stage_dir_bg = stage_dir.clone();
    let staged_exe_bg = staged_exe.clone();
    config.auto_update_fetcher = Some(AutoUpdateFetcher::new(move |_| {
        Ok(Some(StagedAutoUpdate {
            id: "deadbeef".into(),
            version: "edge-deadbeef".into(),
            staged_exe: staged_exe_bg.clone(),
            cleanup_dir: stage_dir_bg.clone(),
        }))
    }));

    let mut game = LeapGame::new([0.0, 0.0, 0.0], [500_000.0, 0.0, 0.0], 0.0);
    game.mock.set_default(
        "get_respawn_state",
        json!({
            "phase": "choosing_location",
            "locations": [{
                "title": "Test Creche",
                "method": "new_hull",
                "solar_system_id": 42001,
                "solar_system_name": "TestSys",
                "spawn_index": 0,
                "method_index": 0,
                "available": true,
            }]
        }),
    );

    let overlay = LocalOverlay::default();
    let mut session = begin(&mut game, &config, &overlay).await;
    // Clear exe_path so watch_auto_update stages the binary and records a wait reason without
    // spawning a real OS swap helper process during this unit test.
    session.status.exe_path = None;

    // Tick 1 launches the off-thread update check while in auto_respawn_wait.
    assert!(session.step_once().await.unwrap().is_none());
    // Wait briefly for the blocking stub fetcher to finish, then run Tick 2 to collect it.
    for _ in 0..20 {
        if session.auto_update.staged.is_some() {
            break;
        }
        #[allow(clippy::disallowed_methods)]
        tokio::time::sleep(Duration::from_millis(15)).await;
        assert!(session.step_once().await.unwrap().is_none());
    }
    assert!(
        session.auto_update.staged.is_some(),
        "auto_update must check and stage updates while waiting on the respawn screen"
    );

    let status_raw = std::fs::read_to_string(&config.status_file).unwrap();
    let st: DaemonStatus = serde_json::from_str(&status_raw).unwrap();
    assert!(st.ticks >= 1, "daemon.status.json must advance ticks during auto_respawn_wait");
    assert!(st.updated_ms > 0, "daemon.status.json must refresh updated_ms");
    assert_eq!(st.safe_to_restart, Some(true), "respawn screen wait must report safe_to_restart=true");
    assert!(
        matches!(st.auto_update_state.as_deref(), Some("staged" | "waiting")),
        "expected staged/waiting auto_update_state, got {:?}",
        st.auto_update_state
    );
    assert!(
        st.auto_update_checked_ms.is_some(),
        "expected auto_update_checked_ms after completed check"
    );
    assert!(
        session
            .client
            .mock
            .history()
            .iter()
            .all(|c| c.command != "respawn_at"),
        "auto-update on respawn screen must never pick a respawn location"
    );

    // Writing a safe-only no-relaunch swap request (as ghub or gmind update does) must be
    // honored immediately during auto_respawn_wait.
    write_swap_request_full(
        &config.control_file,
        "ghub backup auto-update",
        true,
        true,
    )
    .unwrap();
    let report = session
        .step_once()
        .await
        .unwrap()
        .expect("swap request must be honored during auto_respawn_wait");
    assert_eq!(report.exit_code, Some(SWAP_RELAUNCH_EXIT_CODE));
    assert!(
        report.stop_reason.as_deref().is_some_and(|r| r.contains("ghub backup auto-update")),
        "{:?}",
        report.stop_reason
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn fly_order_is_accepted_during_slow_non_goal_step_without_ipc_timeout() {
    use crate::script_ipc::{ClaimMode, ScriptIpcPaths, ScriptRequest, ScriptResponse};

    // Replays the 15 s script IPC timeout during a slow post-failure P1:shield raise (~19 s):
    // while carry_out runs a non-goal step (!is_of_goal) for 20 s, an incoming Fly request on
    // disk must be accepted within ~1-2 s instead of waiting for carry_out to finish and timing out.
    let (dir, config) = in_folder("fly_during_slow_non_goal_step");
    let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
    ipc.ensure_dirs().unwrap();
    let mut game = LeapGame::new([0.0, 0.0, 0.0], [500_000.0, 0.0, 0.0], 0.0);
    // Raising a Displacement Shield takes ~18-20 s inside carry_out (exact P1:shield window).
    game.shield = Some(crate::exec::leap_game::Shield::down());
    let overlay = LocalOverlay::default();
    let mut session = begin(&mut game, &config, &overlay).await;
    let mut tick = session.observe().await.unwrap().expect("tick");
    let shield_order = Order::new(
        CommandProposal {
            priority: 1,
            goal_id: "P1:shield".into(),
            resource: ResourceSlot::ShipSystem,
            command: ShipCommand::ExecuteStep {
                step: Box::new(Step::Shield { up: true, beside_parked: None }),
                known_wrecks: Vec::new(),
                drill_reach_m: None,
                drill_standoff_m: None,
                has_following_drill: false,
                next_drill_pilot: None,
            },
            reason: "raise shield after failure".into(),
        },
        RunOptions {
            active_goal_id: None,
            ..session.options.clone()
        },
        None,
    );

    let ipc_client = ipc.clone();
    let steps = crate::step::parse_mission_str(r#"[{"do": "look"}]"#).unwrap();
    let (carry_res, fly_res) = tokio::join!(
        session.carry_out(&shield_order, &mut tick),
        async move {
            #[allow(clippy::disallowed_methods)]
            tokio::time::sleep(Duration::from_secs(2)).await;
            ipc_client
                .round_trip(
                    "req-fly-during-shield",
                    ScriptRequest::Fly {
                        script_id: "coord-ipc".into(),
                        claim_seq: None,
                        order_id: "ord-during-shield".into(),
                        steps,
                        requires: Default::default(),
                        when_attacked: None,
                        max_death_chance: None, raider_outlook_s: None, loot_kills: None, max_gear_loss_chance: None,
                        avoid_zones: vec![],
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
                        allow_rights: vec![],
                        mode: ClaimMode::Normal,
                    },
                    Duration::from_secs(15),
                )
                .await
        }
    );
    carry_res.expect("P1:shield raise should succeed");
    let resp = fly_res.expect("Fly must be answered before 15 s timeout while P1:shield waits");
    assert!(
        matches!(resp, ScriptResponse::Accepted { ref order_id, .. } if order_id == "ord-during-shield"),
        "expected Accepted during P1:shield raise, got {resp:?}"
    );
    assert!(
        session
            .state
            .goals
            .iter()
            .any(|g| g.order_id.as_deref() == Some("ord-during-shield")),
        "accepted order must be queued in daemon state"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn script_see_sections_and_call_trip_detail_preserve_json_payload() {
    use crate::script_ipc::{OrderOutcome, ScriptRequest, ScriptResponse};

    // 1. SEE_TOPICS includes "sections" and ArbiterState::remember populates OrderOutcome.detail
    //    from a completed Step::Call's progress["call_result"].
    assert!(crate::script::SEE_TOPICS.contains(&"sections"));
    let steps = parse_mission_str(r#"[{"do": "call", "command": "list_sections", "arguments": {}}]"#).unwrap();
    let mut goal = crate::arbiter::mission_to_active_goal("call-1", 2, "sha", &steps).unwrap();
    goal.order_id = Some("ord-sections".into());
    match &mut goal.goal {
        crate::arbiter::GoalKind::DelegatedStep { progress, completed, .. } => {
            *progress = json!({"call_result": {"section_count": 3, "exterior_limit": 12}});
            *completed = true;
        }
        crate::arbiter::GoalKind::Sequence { steps: gs, cursor } => {
            if let crate::arbiter::GoalKind::DelegatedStep { progress, completed, .. } = &mut gs[*cursor] {
                *progress = json!({"call_result": {"section_count": 3, "exterior_limit": 12}});
                *completed = true;
            }
        }
        other => panic!("unexpected goal kind: {other:?}"),
    }
    let mut st = ArbiterState::default();
    st.remember(goal);
    let out: &OrderOutcome = st.order_outcomes.get("ord-sections").expect("outcome recorded");
    assert_eq!(out.detail, Some(json!({"section_count": 3, "exterior_limit": 12})));

    // 2. `see("sections")` calls `list_sections` and returns the JSON payload directly.
    let (dir, config) = in_folder("see_sections_script");
    let mut game = LeapGame::new([0.0, 0.0, 0.0], [500_000.0, 0.0, 0.0], 0.0);
    game.mock.set_default(
        "list_sections",
        json!({"section_count": 2, "sections": [{"section_id": 10}]}),
    );
    let overlay = LocalOverlay::default();
    let mut session = begin(&mut game, &config, &overlay).await;
    let tick = session.observe().await.unwrap().expect("tick");
    let resp = session.answer_script_see("sections", &tick.world).await;
    let ScriptResponse::Seen { data } = resp else {
        panic!("expected Seen for see(sections), got {resp:?}");
    };
    assert_eq!(data["section_count"], 2);
    // Also verify ScriptRequest::Fly round-trips override_escape cleanly.
    let fly = ScriptRequest::Fly {
        script_id: "s".into(),
        claim_seq: None,
        order_id: "o".into(),
        steps: vec![],
        requires: Default::default(),
        when_attacked: None,
        max_death_chance: None, raider_outlook_s: None, loot_kills: None, max_gear_loss_chance: None,
        avoid_zones: vec![],
        override_escape: true,
        shield_on_failure: false,
        fuel_reserve_kg: Some(0.0),
        return_casts: Some(0),
        max_shell_injuries: None,
        on_stranger: None,
        on_escape: None,
        check_in_every_s: None,
        stuck_after_check_ins: None,
        switch_wait_s: None,
        max_online_leaps: None,
        allow_rights: vec![],
        mode: ClaimMode::Normal,
    };
    let wire = serde_json::to_string(&fly).unwrap();
    let back: ScriptRequest = serde_json::from_str(&wire).unwrap();
    assert_eq!(back, fly);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn script_see_recipes_merges_fitted_facilities_normalizes_slots_and_drives_make_script() {
    use crate::script_ipc::{ClaimMode, ScriptResponse};

    assert!(crate::script::SEE_TOPICS.contains(&"recipes"));

    let (dir, config) = in_folder("see_recipes_script");
    let mut game = LeapGame::new([0.0, 0.0, 0.0], [500_000.0, 0.0, 0.0], 0.0);

    // 1. Ship fits two Emergency Printers (one offline, one online), one Printer, and one
    //    Emergency Processor. `see("recipes")` must query each distinct facility type once
    //    (preferring the online Emergency Printer), merge shared recipes' `facilities` and
    //    `max_runs`, and normalize missing `traits`/`qualifying_types` to `[]` as in recipes.json.
    game.mock.set_default(
        "list_industry",
        json!({
            "modules": [
                {"module_id": 101, "name": "Emergency Printer", "kind": "printer", "online": false, "job": null},
                {"module_id": 102, "name": "Emergency Printer", "kind": "printer", "online": true, "job": null},
                {"module_id": 201, "name": "Printer", "kind": "printer", "online": true, "job": null},
                {"module_id": 301, "name": "Emergency Processor", "kind": "processor", "online": true, "job": null}
            ]
        }),
    );
    let r69_inputs = json!([
        {
            "index": 0,
            "name": "Structural metal",
            "per_run": 1348.77,
            "per_run_m3": 0.17047,
            "unit": "kg",
            "type_id": null,
            "traits": ["Structural"],
            "qualifying_types": [
                {"type_id": 96703, "type_name": "Copper"},
                {"type_id": 96710, "type_name": "Nickel-iron"}
            ]
        },
        {
            "index": 1,
            "name": "Reinforcement",
            "per_run": 205.95,
            "per_run_m3": 0.05682,
            "unit": "kg",
            "type_id": null,
            "traits": ["Reinforcement"],
            "qualifying_types": [
                {"type_id": 96711, "type_name": "Olivine"},
                {"type_id": 96713, "type_name": "Silica"}
            ]
        }
    ]);
    let reply_102 = json!({
        "module_id": 102,
        "recipes": [
            {
                "recipe_id": 69,
                "name": "Structural Plate",
                "kind": "print",
                "max_runs": 500,
                "run_seconds": 5.0,
                "inputs_per_run": r69_inputs,
                "outputs_per_run": [
                    {"index": 0, "name": "Structural Plate", "per_run": 150.0, "unit": "units", "type_id": 98214}
                ]
            },
            {
                "recipe_id": 198,
                "name": "Control Frame",
                "kind": "print",
                "max_runs": 100,
                "run_seconds": 10.0,
                "inputs_per_run": [
                    {"index": 0, "name": "Logic Die", "per_run": 1.0, "unit": "units", "type_id": 98100}
                ],
                "outputs_per_run": [
                    {"index": 0, "name": "Control Frame", "per_run": 3.0, "unit": "units", "type_id": 98101}
                ]
            }
        ]
    });
    let reply_201 = json!({
        "module_id": 201,
        "recipes": [
            {
                "recipe_id": 69,
                "name": "Structural Plate",
                "kind": "print",
                "max_runs": 1000,
                "run_seconds": 5.0,
                "inputs_per_run": r69_inputs,
                "outputs_per_run": [
                    {"index": 0, "name": "Structural Plate", "per_run": 150.0, "unit": "units", "type_id": 98214}
                ]
            }
        ]
    });
    let reply_301 = json!({
        "module_id": 301,
        "recipes": [
            {
                "recipe_id": 12,
                "name": "Inkstone",
                "kind": "refine",
                "max_runs": 25,
                "run_seconds": 1.0,
                "inputs_per_run": [
                    {"index": 0, "name": "Inkstone", "per_run": 1.0, "unit": "units", "type_id": 97937}
                ],
                "outputs_per_run": [
                    {"index": 0, "name": "Olivine", "per_run": 1346.0, "unit": "kg", "type_id": 96711}
                ]
            }
        ]
    });
    // Queue two rounds of replies: round 1 for direct answer_script_see, round 2 for run_script.
    for _ in 0..2 {
        game.mock.push_reply("list_recipes", reply_102.clone());
        game.mock.push_reply("list_recipes", reply_201.clone());
        game.mock.push_reply("list_recipes", reply_301.clone());
    }
    game.mock.set_default(
        "list_modules",
        json!({
            "modules": [
                {"module_id": 102, "type_name": "Emergency Printer", "online": true},
                {"module_id": 201, "type_name": "Printer", "online": true},
                {"module_id": 301, "type_name": "Emergency Processor", "online": true}
            ]
        }),
    );
    game.mock.set_default(
        "list_cargo",
        json!({
            "items": [
                {"item_id": 1, "type_name": "Nickel-iron", "quantity": 5000.0, "volume": 0.63},
                {"item_id": 2, "type_name": "Copper", "quantity": 100.0, "volume": 0.011},
                {"item_id": 3, "type_name": "Olivine", "quantity": 1000.0, "volume": 0.30}
            ],
            "containers": [{"free": 50.0, "capacity": 100.0}]
        }),
    );

    let overlay = LocalOverlay::default();
    let mut session = begin(&mut game, &config, &overlay).await;
    let tick = session.observe().await.unwrap().expect("tick");
    let resp = session.answer_script_see("recipes", &tick.world).await;
    let ScriptResponse::Seen { data } = resp else {
        panic!("expected Seen for see(recipes), got {resp:?}");
    };
    let recs = data["recipes"].as_array().expect("recipes array");
    assert_eq!(recs.len(), 3, "expected 3 merged recipes sorted by recipe_id: {data}");
    assert_eq!(recs[0]["recipe_id"], 12);
    assert_eq!(recs[0]["kind"], "refine");
    assert_eq!(recs[0]["facilities"], json!(["Emergency Processor"]));
    assert_eq!(recs[0]["inputs_per_run"][0]["traits"], json!([]));
    assert_eq!(recs[0]["inputs_per_run"][0]["qualifying_types"], json!([]));

    assert_eq!(recs[1]["recipe_id"], 69);
    assert_eq!(recs[1]["kind"], "print");
    assert_eq!(recs[1]["facilities"], json!(["Emergency Printer", "Printer"]));
    assert_eq!(recs[1]["max_runs"], 1000);
    assert_eq!(recs[1]["run_seconds"], 5.0);
    assert_eq!(recs[1]["inputs_per_run"][0]["per_run_m3"], 0.17047);
    assert_eq!(recs[1]["outputs_per_run"][0]["name"], "Structural Plate");

    assert_eq!(recs[2]["recipe_id"], 198);
    assert_eq!(recs[2]["facilities"], json!(["Emergency Printer"]));
    assert_eq!(recs[2]["inputs_per_run"][0]["traits"], json!([]));
    assert_eq!(recs[2]["inputs_per_run"][0]["qualifying_types"], json!([]));

    let called_modules: Vec<u64> = game
        .mock
        .history()
        .iter()
        .filter(|c| c.command == "list_recipes")
        .filter_map(|c| c.arguments["module_id"].as_u64())
        .collect();
    assert_eq!(
        called_modules,
        vec![102, 201, 301],
        "must skip duplicate offline module 101 and query each distinct facility once"
    );

    // 2. End-to-end mission script reading `see("recipes")["recipes"]` with make.py's exact
    //    slot/qualifying_types/traits/facilities lookup runs cleanly in `run_script`.
    let make_probe_script = r#"
book = see("recipes")["recipes"]
hold = see("hold")
fitted = [m["type_name"] for m in see("machines")["modules"]]

def check_make(item, count):
    known = [r for r in book if r["kind"] == "print" and r["outputs_per_run"][0]["name"] == item]
    if not known:
        stuck(f"no recipe for {item}")
    recipe = known[0]
    gives = recipe["outputs_per_run"][0]["per_run"]
    runs = int(-(-count // gives))
    for slot in recipe["inputs_per_run"]:
        mats = [q["type_name"] for q in slot["qualifying_types"]] or [slot["name"]]
        _ = [t for t in slot["traits"]]
        assert len(mats) >= 1
    machines = [kind for kind in recipe["facilities"] if kind in fitted]
    assert len(machines) >= 1
    return (recipe["recipe_id"], runs, machines[0], recipe["max_runs"], recipe["run_seconds"])

r69 = check_make("Structural Plate", 300)
r198 = check_make("Control Frame", 3)
progress({"r69_runs": r69[1], "r69_max": r69[3], "r198_id": r198[0]})
"#;
    let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
    let mut transport = fast_transport(ipc, "make-recipes", ClaimMode::Normal, routine_rights());
    let daemon_task = run_daemon_until(&mut game, &config, &overlay, stop_rx);
    let script_task = async {
        let rep = run_script(make_probe_script, &ScriptRunConfig::default(), &mut transport)
            .await
            .unwrap();
        let _ = stop_tx.send(());
        rep
    };
    let (_state, rep) = tokio::join!(daemon_task, script_task);
    assert!(rep.completed, "script using see(recipes) must complete: {rep:?}");
    let last = rep.progress.last().expect("progress recorded");
    assert_eq!(last.get("r69_runs"), Some(&2.0));
    assert_eq!(last.get("r69_max"), Some(&1000.0));
    assert_eq!(last.get("r198_id"), Some(&198.0));

    // 3. No fitted industrial modules -> empty `{"recipes": []}`; RPC error -> execution_error.
    game.mock.set_default("list_industry", json!({"modules": []}));
    {
        let mut session2 = begin(&mut game, &config, &overlay).await;
        let tick2 = session2.observe().await.unwrap().expect("tick2");
        let empty_resp = session2.answer_script_see("recipes", &tick2.world).await;
        assert_eq!(empty_resp, ScriptResponse::Seen { data: json!({"recipes": []}) });
    }

    game.mock.set_default(
        "list_industry",
        json!({"modules": [{"module_id": 401, "name": "Printer", "kind": "printer", "online": true}]}),
    );
    game.mock.push_error(
        "list_recipes",
        gmind_client::GameError::new(-32000, "game_error", "recipes unavailable"),
    );
    {
        let mut session3 = begin(&mut game, &config, &overlay).await;
        let tick3 = session3.observe().await.unwrap().expect("tick3");
        let err_resp = session3.answer_script_see("recipes", &tick3.world).await;
        assert!(
            matches!(err_resp, ScriptResponse::Error { ref reason, .. } if reason == "execution_error"),
            "expected execution_error when list_recipes fails, got {err_resp:?}"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn session_fuel_gating_and_advisory_honor_mission_fuel_overrides() {
    use crate::script_ipc::{ClaimMode, OrderState, ScriptRequest, ScriptResponse};

    let (dir, config) = in_folder("session_fuel_overrides");
    let mut game = LeapGame::new([0.0, 0.0, 0.0], [500_000.0, 0.0, 0.0], 0.0);
    // 350 kg in fuel bays + 400 kg Organics + 45 Oxidiser (producible ~754 kg D-Fuel, total ~1,104 kg).
    // Default overlay floor (away): 4 return casts * 170 + 200 = 880 kg; 1 outbound cast trip = 1,050 kg.
    game.fuel_kg = 350.0;
    game.mock.set_default(
        "list_cargo",
        json!({
            "items": [
                {"type_name": "Organics", "quantity": 400.0},
                {"type_name": "Oxidiser", "quantity": 45.0}
            ]
        }),
    );
    let mut overlay = LocalOverlay::default();
    overlay.fuel.home_system_id = Some(30_000_099);
    overlay.fuel.return_casts_from_away = Some(4);
    overlay.fuel.escape_reserve_kg = Some(200.0);
    overlay.fuel.per_cast_fuel_kg = Some(170.0);
    overlay.fuel.bingo_enforce = Some(true);

    let mut session = begin(&mut game, &config, &overlay).await;
    let cast_steps = parse_mission_str(r#"[{"do": "cast", "point": [1000000.0, 0.0, 0.0]}]"#).unwrap();

    // 1. Negative fuel_reserve_kg is refused with invalid_step.
    let tick = session.observe().await.unwrap().expect("tick");
    let (bad_resp, _) = session
        .handle_script_request(
            ScriptRequest::Fly {
                script_id: "s-bad".into(),
                claim_seq: None,
                order_id: "ord-bad".into(),
                steps: cast_steps.clone(),
                requires: Default::default(),
                when_attacked: None,
                max_death_chance: None, raider_outlook_s: None, loot_kills: None, max_gear_loss_chance: None,
                avoid_zones: vec![],
                override_escape: false,
        shield_on_failure: false,
                fuel_reserve_kg: Some(-1.0),
                return_casts: Some(0),
                max_shell_injuries: None,
                on_stranger: None,
                on_escape: None,
                check_in_every_s: None,
                stuck_after_check_ins: None,
        switch_wait_s: None,
        max_online_leaps: None,
                allow_rights: vec![],
                mode: ClaimMode::Normal,
            },
            &tick.world,
        )
        .await;
    assert!(
        matches!(bad_resp, ScriptResponse::Outcome { ref outcome, .. } if outcome.state == OrderState::Refused && outcome.reason == "invalid_step"),
        "negative fuel_reserve_kg must be refused: {bad_resp:?}"
    );

    // 2. Default mission (no overrides): gets the 880 kg fuel advisory and watch_fuel holds departure
    //    to print up to 1,050 kg (1 outbound + 4 return casts + 200 kg reserve).
    let (def_resp, _) = session
        .handle_script_request(
            ScriptRequest::Fly {
                script_id: "s-default".into(),
                claim_seq: None,
                order_id: "ord-default".into(),
                steps: cast_steps.clone(),
                requires: Default::default(),
                when_attacked: None,
                max_death_chance: None, raider_outlook_s: None, loot_kills: None, max_gear_loss_chance: None,
                avoid_zones: vec![],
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
                allow_rights: vec![],
                mode: ClaimMode::Normal,
            },
            &tick.world,
        )
        .await;
    let ScriptResponse::Accepted { advisory: def_adv, .. } = def_resp else {
        panic!("expected Accepted for default mission, got {def_resp:?}");
    };
    assert!(
        def_adv.as_deref().is_some_and(|a| a.contains("880 kg")),
        "default mission must warn against 880 kg overlay floor, got {def_adv:?}"
    );
    let mut tick_def = session.observe().await.unwrap().expect("tick_def");
    let hr_def = tick_def.headroom.clone().expect("headroom");
    assert_eq!(session.pre_departure_fuel_target(&tick_def.world.snap, &hr_def), Some(1_050.0));
    session.watch_fuel(&mut tick_def, false);
    assert!(
        tick_def.fuel_hold_goal.is_some(),
        "default mission with 350 kg ready (< 1,050 kg trip) must be held for pre-departure print"
    );

    // Clear default goal and release script claim so we can test zero-override and custom-override missions.
    session.state.goals.clear();
    session.state.script_claim = None;

    // 3. Zero overrides (fuel_reserve_kg=0, return_casts=0): NO fuel advisory (floor = 0 kg),
    //    pre_departure_fuel_target = 170 kg (just the outbound cast), and watch_fuel does NOT hold at 350 kg.
    let tick2 = session.observe().await.unwrap().expect("tick2");
    let (zero_resp, _) = session
        .handle_script_request(
            ScriptRequest::Fly {
                script_id: "s-zero".into(),
                claim_seq: None,
                order_id: "ord-zero".into(),
                steps: cast_steps.clone(),
                requires: Default::default(),
                when_attacked: None,
                max_death_chance: None, raider_outlook_s: None, loot_kills: None, max_gear_loss_chance: None,
                avoid_zones: vec![],
                override_escape: false,
        shield_on_failure: false,
                fuel_reserve_kg: Some(0.0),
                return_casts: Some(0),
                max_shell_injuries: None,
                on_stranger: None,
                on_escape: None,
                check_in_every_s: None,
                stuck_after_check_ins: None,
        switch_wait_s: None,
        max_online_leaps: None,
                allow_rights: vec![],
                mode: ClaimMode::Normal,
            },
            &tick2.world,
        )
        .await;
    let ScriptResponse::Accepted { advisory: zero_adv, .. } = zero_resp else {
        panic!("expected Accepted for zero-override mission, got {zero_resp:?}");
    };
    assert_eq!(zero_adv, None, "zero-override mission must not emit an 880 kg fuel advisory");
    let mut tick_zero = session.observe().await.unwrap().expect("tick_zero");
    let hr_zero = tick_zero.headroom.clone().expect("headroom");
    assert_eq!(session.pre_departure_fuel_target(&tick_zero.world.snap, &hr_zero), Some(170.0));
    session.watch_fuel(&mut tick_zero, false);
    assert_eq!(
        tick_zero.fuel_hold_goal, None,
        "zero-override mission with 350 kg ready (>= 170 kg trip) must not be held by watch_fuel"
    );

    // 4. Custom override (fuel_reserve_kg=300, return_casts=1): advisory uses 470 kg floor,
    //    pre_departure_fuel_target = 640 kg, and watch_fuel holds departure at 350 kg ready.
    session.state.goals.clear();
    session.state.script_claim = None;
    let tick3 = session.observe().await.unwrap().expect("tick3");
    let (custom_resp, _) = session
        .handle_script_request(
            ScriptRequest::Fly {
                script_id: "s-custom".into(),
                claim_seq: None,
                order_id: "ord-custom".into(),
                steps: cast_steps,
                requires: Default::default(),
                when_attacked: None,
                max_death_chance: None, raider_outlook_s: None, loot_kills: None, max_gear_loss_chance: None,
                avoid_zones: vec![],
                override_escape: false,
        shield_on_failure: false,
                fuel_reserve_kg: Some(300.0),
                return_casts: Some(1),
                max_shell_injuries: None,
                on_stranger: None,
                on_escape: None,
                check_in_every_s: None,
                stuck_after_check_ins: None,
        switch_wait_s: None,
        max_online_leaps: None,
                allow_rights: vec![],
                mode: ClaimMode::Normal,
            },
            &tick3.world,
        )
        .await;
    let ScriptResponse::Accepted { advisory: custom_adv, .. } = custom_resp else {
        panic!("expected Accepted for custom-override mission, got {custom_resp:?}");
    };
    assert!(
        custom_adv.as_deref().is_some_and(|a| a.contains("470 kg")),
        "custom mission must warn against its 470 kg floor (1*170 + 300), got {custom_adv:?}"
    );
    let mut tick_custom = session.observe().await.unwrap().expect("tick_custom");
    let hr_custom = tick_custom.headroom.clone().expect("headroom");
    assert_eq!(session.pre_departure_fuel_target(&tick_custom.world.snap, &hr_custom), Some(640.0));
    session.watch_fuel(&mut tick_custom, false);
    assert!(
        tick_custom.fuel_hold_goal.is_some(),
        "custom mission with 350 kg ready (< 640 kg trip) must be held for pre-departure print"
    );

    // 5. A tank Section detached on the way takes its fuel along: 1,200 kg ready would do for the 1,050 kg trip, but
    //    not with 400 kg of them left behind.
    session.state.script_claim = None;
    session.state.goals = vec![crate::arbiter::tests::goal_of(
        r#"[{"do": "cast", "point": [1000000.0, 0.0, 0.0]},
            {"do": "detach_section", "section_id": 20, "confirm": true, "expected_sections_leaving": 1},
            {"do": "flight", "to": "home"}]"#,
    )];
    let mut tick_detach = session.observe().await.unwrap().expect("tick_detach");
    session.polls.store_modules(json!({"modules": [{"module_id": 2, "placement": {"section_id": 20}}]}), 0);
    tick_detach.world.snap.fuel_by_tank = vec![("2".to_owned(), 400.0)];
    let headroom = tick_detach.headroom.as_mut().expect("headroom");
    (headroom.total_fuel_kg, headroom.ready_fuel_kg) = (2_000.0, 1_200.0);
    session.watch_fuel(&mut tick_detach, false);
    assert!(
        tick_detach.fuel_hold_goal.as_ref().is_some_and(|(_, why)| {
            why.contains("trip 1450 kg, of which 400 kg leave in the tanks of the Section to be detached")
        }),
        "{:?}",
        tick_detach.fuel_hold_goal
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn poll_after_dropped_unreadable_goal_returns_outcome_unknown_not_order_unknown() {
    let (dir, config) = in_folder("script_dropped_goal_poll");
    let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
    let overlay = LocalOverlay::default();
    let mut game = LeapGame::new([0.0, 0.0, 0.0], [500_000.0, 0.0, 0.0], 40.0);

    // Pre-seed daemon_state.json with an active script goal whose step is unknown to this version
    // (as happens across an upgrade or rollback that changes Step variants).
    let state_path = config.status_file.with_file_name("daemon_state.json");
    let mut raw = serde_json::to_value(ArbiterState::default()).unwrap();
    raw["goals"] = json!([{
        "id": "haul-dropped",
        "priority": 1,
        "order_id": "haul#900",
        "script_id": "coord",
        "goal": {
            "kind": "delegated_step",
            "step": {"do": "unknown_future_step_v99", "to": "home"}
        }
    }]);
    std::fs::write(&state_path, serde_json::to_string_pretty(&raw).unwrap()).unwrap();

    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let daemon = run_daemon_until(&mut game, &config, &overlay, stop_rx);
    let client_side = async {
        let resp = ipc
            .round_trip(
                "poll-dropped",
                ScriptRequest::Poll {
                    script_id: "coord".into(),
                    claim_seq: None,
                    order_id: "haul#900".into(),
                },
                Duration::from_secs(10),
            )
            .await
            .unwrap();
        match resp {
            ScriptResponse::Outcome { outcome, .. } => {
                assert!(!outcome.done, "{outcome:?}");
                assert_eq!(outcome.state, crate::script_ipc::OrderState::Failed, "{outcome:?}");
                assert_eq!(outcome.reason, "outcome_unknown", "{outcome:?}");
                assert_ne!(outcome.reason, "order_unknown", "{outcome:?}");
            }
            other => panic!("expected outcome_unknown Outcome, got {other:?}"),
        }
        let _ = stop_tx.send(());
    };
    tokio::join!(daemon, client_side);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn script_of_20_list_modules_calls_ends_under_5s_with_safety_look_before_each_order() {
    let (dir, config) = in_folder("script_20_calls_fast");
    assert_eq!(config.tick_interval, Duration::from_secs(1));
    let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
    let overlay = LocalOverlay::default();
    let log_path = dir.join("watch.ndjson");
    let sink = crate::telemetry::LogSink::spawn(&log_path, "gmind-daemon").unwrap();

    let (mut game, _) = game_at_rest();
    let source = r#"
for i in range(20):
    r = fly(call(command="list_modules"))
    assert r.done, f"call {i} failed: {r.reason} {r.text}"
"#;

    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let daemon = async {
        let options = RunOptions {
            allow_raw_call: true,
            log: Some(sink.clone()),
            ..RunOptions::by(overlay.clone())
        };
        let signals = Arc::clone(&game.signals);
        let stack = StackWatch::new(config.stack_file.clone());
        let mut session =
            Session::begin(&mut game, Some(&config), stack, &options, 0, signals, LeaseHeartbeat::new())
                .await;
        tokio::select! {
            _ = session.run() => {}
            _ = stop_rx => {}
        }
        session.state.save().unwrap();
    };
    let script_side = async {
        // Let the daemon finish its cold startup tick and refill the rate-limit bucket, matching a
        // live running daemon when `gmind run` starts a script.
        tokio::time::sleep(Duration::from_secs(2)).await;
        let started_at = tokio::time::Instant::now();
        // Use production default LocalDaemonTransport (200 ms poll_interval, not fast_transport).
        let mut transport = LocalDaemonTransport::new(
            ipc.clone(),
            "scr-fast20".to_owned(),
            ClaimMode::Normal,
            routine_rights(),
        );
        let report = run_script(source, &ScriptRunConfig::default(), &mut transport)
            .await
            .unwrap();
        let elapsed = started_at.elapsed();
        let _ = stop_tx.send(());
        (report, elapsed)
    };
    let (_, (report, elapsed)) = tokio::join!(daemon, script_side);
    sink.flush();

    assert!(report.completed, "script must complete: {report:?}");
    assert!(
        elapsed < Duration::from_secs(5),
        "20 list_modules script calls must finish in under 5 s of game time, took {:.3} s",
        elapsed.as_secs_f64()
    );
    // Safety look before each order must still be made (2 warm-up ticks + at least 20 order ticks,
    // plus all 20 list_modules script calls).
    for cmd in ["get_ship_state", "get_shell_status", "get_vitals", "list_ships"] {
        let count = game.calls.get(cmd).copied().unwrap_or(0);
        assert!(
            count >= 22,
            "expected at least 22 {cmd} calls (2 warm-up + 20 order safety looks), got {count}"
        );
    }
    let list_modules = game.calls.get("list_modules").copied().unwrap_or(0);
    assert!(
        list_modules >= 21,
        "expected 1 startup + 20 script list_modules calls, got {list_modules}"
    );

    // Verify step_completed fires immediately when each step finishes (20 of each, in strict
    // action_succeeded -> step_completed order before the next action_started).
    let ops: Vec<Value> = std::fs::read_to_string(&log_path)
        .unwrap()
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .filter(|v| v["kind"] == "operation")
        .collect();
    let names: Vec<&str> = ops
        .iter()
        .filter_map(|v| v["name"].as_str())
        .filter(|n| matches!(*n, "action_started" | "action_succeeded" | "step_completed"))
        .collect();
    let succeeded = names.iter().filter(|&&n| n == "action_succeeded").count();
    let completed = names.iter().filter(|&&n| n == "step_completed").count();
    assert_eq!((succeeded, completed), (20, 20), "expected 20 succeeded and 20 completed: {names:?}");
    let (chunks, rem) = names.as_chunks::<3>();
    assert!(rem.is_empty(), "expected complete 3-event triples: {names:?}");
    for chunk in chunks {
        assert_eq!(
            chunk,
            &["action_started", "action_succeeded", "step_completed"],
            "step_completed must follow action_succeeded immediately before next action_started: {names:?}"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn sustained_cold_40_script_calls_stay_within_game_rate_limit() {
    // Adversarial probe: starting on a cold daemon (no warm-up sleep) and running 40 consecutive
    // `list_modules` calls must pace within Ghost Protocol's 20 req/s / 40 burst limit (never
    // tripping LeapGame's rate-limit panic) while finishing far faster than the old 1 Hz cadence.
    let (dir, config) = in_folder("script_40_calls_cold");
    assert_eq!(config.tick_interval, Duration::from_secs(1));
    let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
    let overlay = LocalOverlay::default();
    let (mut game, _) = game_at_rest();
    let source = r#"
for i in range(40):
    r = fly(call(command="list_modules"))
    assert r.done, f"call {i} failed: {r.reason} {r.text}"
"#;

    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let started_at = tokio::time::Instant::now();
    let daemon = async {
        let options = RunOptions { allow_raw_call: true, ..RunOptions::by(overlay.clone()) };
        let signals = Arc::clone(&game.signals);
        let stack = StackWatch::new(config.stack_file.clone());
        let mut session =
            Session::begin(&mut game, Some(&config), stack, &options, 0, signals, LeaseHeartbeat::new())
                .await;
        tokio::select! {
            _ = session.run() => {}
            _ = stop_rx => {}
        }
        session.state.save().unwrap();
    };
    let script_side = async {
        let mut transport = LocalDaemonTransport::new(
            ipc.clone(),
            "scr-cold40".to_owned(),
            ClaimMode::Normal,
            routine_rights(),
        );
        let report = run_script(source, &ScriptRunConfig::default(), &mut transport)
            .await
            .unwrap();
        let elapsed = started_at.elapsed();
        let _ = stop_tx.send(());
        (report, elapsed)
    };
    let (_, (report, elapsed)) = tokio::join!(daemon, script_side);
    assert!(report.completed, "cold 40-call script must complete: {report:?}");
    assert!(
        elapsed < Duration::from_secs(16),
        "cold 40 list_modules calls should pace cleanly well under 16 s (old 1 Hz took ~80 s), took {:.3} s",
        elapsed.as_secs_f64()
    );
    for cmd in ["get_ship_state", "get_shell_status", "get_vitals", "list_ships", "list_modules"] {
        let count = game.calls.get(cmd).copied().unwrap_or(0);
        assert!(count >= 40, "expected at least 40 {cmd} calls across 40 orders, got {count}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn mission_script_on_escape_reads_forecast_shell_injuries_and_cannot_be_overruled_in_sunlight() {
    let start = [1.5e10, 0.0, 0.0];
    let shade = [1.5e10, 20_000.0, 0.0];

    let make_sun_game = |internal_k: f64, grace: f64, triggered: bool| {
        let mut game = LeapGame::new(start, shade, 0.0);
        let mut sun = gmind_testgame::Sunlight::of(681.0, start, internal_k);
        sun.grace = grace;
        sun.injures = triggered;
        sun.shades = vec![(shade, 700.0)];
        game.ship.internal_k = internal_k;
        game.sunlight = Some(sun);
        game
    };

    let seed_atlas = |dir: &std::path::Path| {
        let mut atlas = ghost_world::Atlas::default();
        let sys = atlas.system_mut(SYS_A);
        sys.record_stars(&[[0.0; 3]], 1_000);
        sys.frostline_m = Some(gmind_testgame::Sunlight::of(681.0, start, 540.0).frostline_m);
        sys.shades.push(ghost_world::atlas::AtlasShade {
            point: shade,
            occluder_ball_id: "rock-shade".into(),
            occluder_type_name: "Asteroid".into(),
            external_k: 2.7,
            verified_ms: 1_000,
            notes: String::new(),
        });
        atlas.save(&dir.join("atlas.json")).unwrap();
    };

    // 1. Default (no on_escape given): overheating in 681 K sun triggers built-in escape to shade.
    {
        let (dir, mut config) = in_folder("policy_escape_default");
        seed_atlas(&dir);
        config.atlas_path = Some(dir.join("atlas.json"));
        let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
        let overlay = LocalOverlay::default();
        let mut game = make_sun_game(540.0, 0.50, true);
        let source = r#"
r = fly(wait(seconds=4, reason="sun_default", until="timer_elapsed"))
"#;
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let mut guard_escapes = 0u64;
        let daemon = async {
            let mut options = RunOptions::by(overlay.clone());
            options.atlas = Some(ghost_world::Atlas::load(&dir.join("atlas.json")).unwrap());
            let signals = Arc::clone(&game.signals);
            let stack = StackWatch::new(config.stack_file.clone());
            let mut session = Session::begin(
                &mut game,
                Some(&config),
                stack,
                &options,
                0,
                signals,
                LeaseHeartbeat::new(),
            )
            .await;
            tokio::select! {
                _ = session.run() => {}
                _ = stop_rx => {}
            }
            guard_escapes = session.status.guard_escapes;
        };
        let script_side = async {
            let mut transport =
                fast_transport(ipc.clone(), "scr-esc-def", ClaimMode::Normal, routine_rights());
            let report = run_script(source, &ScriptRunConfig::default(), &mut transport)
                .await
                .unwrap();
            let _ = stop_tx.send(());
            report
        };
        let (_, report) = tokio::join!(daemon, script_side);
        assert!(report.completed, "default script should finish after escape/resume: {report:?}");
        assert!(
            guard_escapes >= 1,
            "without on_escape, built-in escape must trigger in 681 K overheating sun (guard_escapes={guard_escapes})"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    // 2. Custom on_escape chooses "stay" in 681 K overheating sun after reading
    //    ctx["forecast_shell_injuries"] > 0: no built-in gmind escape overrules it, and it runs
    //    locally inside the daemon while the script waits on fly(...).
    {
        let (dir, mut config) = in_folder("policy_escape_stay_sun");
        seed_atlas(&dir);
        config.atlas_path = Some(dir.join("atlas.json"));
        let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
        let log_path = dir.join("watch.ndjson");
        let overlay = LocalOverlay::default();
        let mut game = make_sun_game(420.0, 0.0, false);
        game.later = vec![(1.0, |game| {
            game.ship.internal_k = 540.0;
            if let Some(sun) = &mut game.sunlight {
                sun.internal_k = 540.0;
                sun.grace = 0.50;
                sun.injures = true;
            }
        })];
        let source = r#"
def stay_in_sun(ctx):
    if ctx["forecast_shell_injuries"] <= 0.5:
        return "escape"
    if not ctx["heat"]["in_sunlight"]:
        return "escape"
    if ctx["forecast_shell_injuries"] < 100.0:
        return {"action": "stay", "reason": "finish sunlit work"}
    return "escape"

r = fly(wait(seconds=4, reason="work_in_sun", until="timer_elapsed"), on_escape=stay_in_sun)
assert r.done, f"on_escape stay must not be overruled: {r.reason} {r.text}"
"#;
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let mut guard_escapes = 0u64;
        let sink = crate::telemetry::LogSink::spawn(&log_path, "test").unwrap();
        let daemon = async {
            let mut options = RunOptions::by(overlay.clone());
            options.atlas = Some(ghost_world::Atlas::load(&dir.join("atlas.json")).unwrap());
            options.log = Some(sink.clone());
            let signals = Arc::clone(&game.signals);
            let stack = StackWatch::new(config.stack_file.clone());
            let mut session = Session::begin(
                &mut game,
                Some(&config),
                stack,
                &options,
                0,
                signals,
                LeaseHeartbeat::new(),
            )
            .await;
            tokio::select! {
                _ = session.run() => {}
                _ = stop_rx => {}
            }
            guard_escapes = session.status.guard_escapes;
        };
        let script_side = async {
            let mut transport =
                fast_transport(ipc.clone(), "scr-esc-stay", ClaimMode::Normal, routine_rights());
            let report = run_script(source, &ScriptRunConfig::default(), &mut transport)
                .await
                .unwrap();
            let _ = stop_tx.send(());
            report
        };
        let (_, report) = tokio::join!(daemon, script_side);
        sink.flush();
        let log = decisions(&log_path);
        assert!(report.completed, "on_escape stay script must complete cleanly: {report:?}");
        assert_eq!(
            guard_escapes, 0,
            "built-in escape must NOT overrule on_escape='stay' in 681 K sun"
        );
        assert!(
            named(&log, "mission_policy_decision")
                .iter()
                .any(|e| e["event"] == "escape" && e["decision"] == "stay"),
            "expected mission_policy_decision(escape=stay) in log: {log:?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    // 3. Custom on_escape triggers early escape when forecast_shell_injuries > 0.5 even while
    //    internal_k is below overheat (where built-in gmind would not escape yet).
    {
        let (dir, mut config) = in_folder("policy_escape_early_sun");
        seed_atlas(&dir);
        config.atlas_path = Some(dir.join("atlas.json"));
        let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
        let log_path = dir.join("watch.ndjson");
        let overlay = LocalOverlay::default();
        let mut game = make_sun_game(420.0, 0.0, false);
        let source = r#"
def leave_on_forecast(ctx):
    if ctx["forecast_shell_injuries"] > 0.5 and not ctx["heat"]["in_shade"]:
        return {"action": "escape", "reason": "forecast shell injury too high"}
    return "stay"

r = fly(wait(seconds=4, reason="sun_check", until="timer_elapsed"), on_escape=leave_on_forecast)
assert r.done, f"expected resume after policy escape: {r.reason} {r.text}"
"#;
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let mut guard_escapes = 0u64;
        let sink = crate::telemetry::LogSink::spawn(&log_path, "test").unwrap();
        let daemon = async {
            let mut options = RunOptions::by(overlay.clone());
            options.atlas = Some(ghost_world::Atlas::load(&dir.join("atlas.json")).unwrap());
            options.log = Some(sink.clone());
            let signals = Arc::clone(&game.signals);
            let stack = StackWatch::new(config.stack_file.clone());
            let mut session = Session::begin(
                &mut game,
                Some(&config),
                stack,
                &options,
                0,
                signals,
                LeaseHeartbeat::new(),
            )
            .await;
            tokio::select! {
                _ = session.run() => {}
                _ = stop_rx => {}
            }
            guard_escapes = session.status.guard_escapes;
        };
        let script_side = async {
            let mut transport =
                fast_transport(ipc.clone(), "scr-esc-early", ClaimMode::Normal, routine_rights());
            let report = run_script(source, &ScriptRunConfig::default(), &mut transport)
                .await
                .unwrap();
            let _ = stop_tx.send(());
            report
        };
        let (_, report) = tokio::join!(daemon, script_side);
        sink.flush();
        let log = decisions(&log_path);
        assert!(report.completed, "early policy escape script must finish: {report:?}");
        assert!(
            guard_escapes >= 1,
            "on_escape='escape' on forecast_shell_injuries must trigger escape even below overheat"
        );
        assert!(
            named(&log, "mission_policy_decision")
                .iter()
                .any(|e| e["event"] == "escape" && e["decision"] == "escape"),
            "expected mission_policy_decision(escape=escape) in log: {log:?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[tokio::test(start_paused = true)]
async fn mission_script_on_stranger_reads_duel_odds_and_governs_escape_stay_and_fight() {
    let until_s = (now_ms() / 1_000) + 3_600;
    let duel_policy_json = json!({
        "schema": "ghost.duel_policy.v1",
        "valid_until_utc": format!("unix:{until_s}"),
        "pilots": {
            "ScaryPilot": {
                "win_p10": 0.15,
                "lose_p90": 0.85,
                "range_policy": [
                    {"max_range_m": 60_000.0, "action": "escape", "lose_p90": 0.85, "leave_lose_p90": 0.10}
                ]
            },
            "EasyPilot": {
                "win_p10": 0.95,
                "lose_p90": 0.02,
                "range_policy": [
                    {"max_range_m": 60_000.0, "action": "hold_fire", "lose_p90": 0.02, "leave_lose_p90": 0.40}
                ]
            }
        }
    })
    .to_string();

    let make_overlay_with_policy = |dir: &std::path::Path, config: &mut DaemonConfig| {
        let policy_path = dir.join("duel_policy.json");
        std::fs::write(&policy_path, &duel_policy_json).unwrap();
        let ov_path = dir.join("overlay.toml");
        std::fs::write(
            &ov_path,
            format!("when_attacked = \"leave\"\nduel_policy_path = {policy_path:?}\n"),
        )
        .unwrap();
        config.overlay_path = Some(ov_path.clone());
        config.duel_policy_path = Some(policy_path);
        crate::overlay::load_overlay_from(&ov_path).unwrap()
    };

    // 1. Custom on_stranger reads duel odds for a passive non-firing ScaryPilot (death_chance 0.85)
    //    and triggers escape even though ScaryPilot has not fired and built-in would stay.
    {
        let (dir, mut config) = in_folder("policy_stranger_escape");
        let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
        let log_path = dir.join("watch.ndjson");
        let overlay = make_overlay_with_policy(&dir, &mut config);
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        game.players = vec![("ScaryPilot", [500_000.0, 0.0, 30_000.0], [0.0; 3])];

        let source = r#"
def leave_if_scary(ctx):
    if (
        ctx["duel"]["has_odds"]
        and ctx["duel"]["death_chance"] > 0.6
        and ctx["strangers"]
        and ctx["strangers"][0]["distance_m"] < 80000
    ):
        return {"action": "escape", "reason": "scary pilot odds"}
    return "default"

r = fly(wait(seconds=10, reason="farming", until="timer_elapsed"), on_stranger=leave_if_scary)
assert not r.done and r.reason == "in_danger", f"expected escape on scary stranger, got {r.state} {r.reason} {r.text}"
"#;
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let mut guard_escapes = 0u64;
        let sink = crate::telemetry::LogSink::spawn(&log_path, "test").unwrap();
        let daemon = async {
            let mut options = RunOptions::by(overlay.clone());
            options.log = Some(sink.clone());
            let signals = Arc::clone(&game.signals);
            let stack = StackWatch::new(config.stack_file.clone());
            let mut session = Session::begin(
                &mut game,
                Some(&config),
                stack,
                &options,
                0,
                signals,
                LeaseHeartbeat::new(),
            )
            .await;
            tokio::select! {
                _ = session.run() => {}
                _ = stop_rx => {}
            }
            guard_escapes = session.status.guard_escapes;
        };
        let script_side = async {
            let mut transport =
                fast_transport(ipc.clone(), "scr-str-esc", ClaimMode::Normal, routine_rights());
            let report = run_script(source, &ScriptRunConfig::default(), &mut transport)
                .await
                .unwrap();
            let _ = stop_tx.send(());
            report
        };
        let (_, report) = tokio::join!(daemon, script_side);
        sink.flush();
        let log = decisions(&log_path);
        assert!(report.completed, "on_stranger escape script must complete: {report:?}");
        assert!(
            guard_escapes >= 1,
            "on_stranger='escape' must trigger escape on passive ScaryPilot"
        );
        assert!(
            named(&log, "mission_policy_decision")
                .iter()
                .any(|e| e["event"] == "stranger" && e["decision"] == "escape"),
            "expected mission_policy_decision(stranger=escape) in log: {log:?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    // 2. Custom on_stranger reads duel odds for EasyPilot (win_chance 0.95, death_chance 0.02)
    //    and chooses "stay" even while EasyPilot actively attacks our ship: built-in escape does
    //    not overrule it and the mission finishes cleanly.
    {
        let (dir, mut config) = in_folder("policy_stranger_stay_in_fight");
        let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
        let log_path = dir.join("watch.ndjson");
        let overlay = make_overlay_with_policy(&dir, &mut config);
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        game.players = vec![("EasyPilot", [500_000.0, 0.0, 22_000.0], [0.0; 3])];
        game.later = vec![(1.0, |game| {
            game.attackers = vec!["EasyPilot"];
            game.ship.hull_damage += 26.0;
            game.tell_of_hit("26 from EasyPilot [TAG] - Cutting Laser - Hits");
        })];

        let source = r#"
def stand_ground(ctx):
    if ctx["duel"]["has_odds"] and ctx["duel"]["win_chance"] > 0.8 and ctx["duel"]["death_chance"] < 0.1:
        return {"action": "stay", "reason": "easy pilot, staying"}
    return "escape"

r = fly(wait(seconds=4, reason="hold_ground", until="timer_elapsed"), on_stranger=stand_ground)
assert r.done, f"on_stranger='stay' must not be overruled under fire: {r.reason} {r.text}"
"#;
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let mut guard_escapes = 0u64;
        let sink = crate::telemetry::LogSink::spawn(&log_path, "test").unwrap();
        let daemon = async {
            let mut options = RunOptions::by(overlay.clone());
            options.log = Some(sink.clone());
            let signals = Arc::clone(&game.signals);
            let stack = StackWatch::new(config.stack_file.clone());
            let mut session = Session::begin(
                &mut game,
                Some(&config),
                stack,
                &options,
                0,
                signals,
                LeaseHeartbeat::new(),
            )
            .await;
            tokio::select! {
                _ = session.run() => {}
                _ = stop_rx => {}
            }
            guard_escapes = session.status.guard_escapes;
        };
        let script_side = async {
            let mut transport =
                fast_transport(ipc.clone(), "scr-str-stay", ClaimMode::Normal, routine_rights());
            let report = run_script(source, &ScriptRunConfig::default(), &mut transport)
                .await
                .unwrap();
            let _ = stop_tx.send(());
            report
        };
        let (_, report) = tokio::join!(daemon, script_side);
        sink.flush();
        let log = decisions(&log_path);
        assert!(report.completed, "on_stranger stay script must complete under fire: {report:?}");
        assert_eq!(
            guard_escapes, 0,
            "built-in escape must NOT overrule on_stranger='stay' even under attack"
        );
        assert!(
            named(&log, "mission_policy_decision")
                .iter()
                .any(|e| e["event"] == "stranger" && e["decision"] == "stay"),
            "expected mission_policy_decision(stranger=stay) in log: {log:?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    // 3a. Custom on_stranger chooses "fight" WITHOUT Right::AttackPlayer: refused, Railgun never fires.
    {
        let (dir, mut config) = in_folder("policy_stranger_fight_refused_without_right");
        let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
        let log_path = dir.join("watch.ndjson");
        let overlay = make_overlay_with_policy(&dir, &mut config);
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        game.fit_railgun("activate_module");
        game.players = vec![("EasyPilot", [500_000.0, 0.0, 22_000.0], [0.0; 3])];
        game.later = vec![(1.0, |game| {
            game.attackers = vec!["EasyPilot"];
            game.ship.hull_damage += 26.0;
            game.tell_of_hit("26 from EasyPilot [TAG] - Cutting Laser - Hits");
        })];

        let source = r#"
def fight_easy(ctx):
    if ctx["duel"]["has_odds"] and ctx["duel"]["death_chance"] < 0.1:
        return "fight"
    return "escape"

r = fly(wait(seconds=4, reason="hold_and_fight", until="timer_elapsed"), on_stranger=fight_easy)
"#;
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let sink = crate::telemetry::LogSink::spawn(&log_path, "test").unwrap();
        let daemon = async {
            let mut options = RunOptions::by(overlay.clone());
            options.log = Some(sink.clone());
            let signals = Arc::clone(&game.signals);
            let stack = StackWatch::new(config.stack_file.clone());
            let mut session = Session::begin(
                &mut game,
                Some(&config),
                stack,
                &options,
                0,
                signals,
                LeaseHeartbeat::new(),
            )
            .await;
            tokio::select! {
                _ = session.run() => {}
                _ = stop_rx => {}
            }
        };
        let script_side = async {
            let mut transport =
                fast_transport(ipc.clone(), "scr-str-fight-no-right", ClaimMode::Normal, routine_rights());
            let _ = tokio::time::timeout(
                Duration::from_secs(6),
                run_script(source, &ScriptRunConfig::default(), &mut transport),
            )
            .await;
            let _ = stop_tx.send(());
        };
        tokio::join!(daemon, script_side);
        sink.flush();
        let log = decisions(&log_path);
        assert!(
            named(&log, "policy_fight_refused")
                .iter()
                .any(|e| e["event"] == "stranger"),
            "expected policy_fight_refused when Right::AttackPlayer is not granted: {log:?}"
        );
        let railgun_shots = game
            .calls
            .get("activate_module")
            .copied()
            .unwrap_or(0)
            .saturating_sub(game.engaged.len());
        assert_eq!(
            railgun_shots,
            0,
            "routine_rights() must NOT fire Railgun via on_stranger='fight': calls={:?} leap_engaged={}",
            game.calls,
            game.engaged.len()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    // 3b. Custom on_stranger chooses "fight" WITH Right::AttackPlayer while overlay says
    //     when_attacked="leave": ship fires its fitted Railgun at EasyPilot instead of fleeing,
    //     and once EasyPilot leaves the foreground mission resumes instead of being dropped.
    {
        let (dir, mut config) = in_folder("policy_stranger_fight");
        let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
        let log_path = dir.join("watch.ndjson");
        let overlay = make_overlay_with_policy(&dir, &mut config);
        let mut game = LeapGame::new([500_000.0, 0.0, 0.0], [0.0; 3], 0.0);
        game.fit_railgun("activate_module");
        game.players = vec![("EasyPilot", [500_000.0, 0.0, 22_000.0], [0.0; 3])];
        game.later = vec![
            (1.0, |game| {
                game.attackers = vec!["EasyPilot"];
                game.ship.hull_damage += 26.0;
                game.tell_of_hit("26 from EasyPilot [TAG] - Cutting Laser - Hits");
            }),
            (3.0, |game| {
                game.attackers.clear();
                game.players.clear();
            }),
        ];

        let source = r#"
def fight_easy(ctx):
    if ctx["duel"]["has_odds"] and ctx["duel"]["death_chance"] < 0.1:
        return "fight"
    return "escape"

r = fly(wait(seconds=5, reason="hold_and_fight", until="timer_elapsed"), on_stranger=fight_easy)
assert r.done, f"foreground mission must resume after policy fight ends, got {r.state} {r.reason} {r.text}"
"#;
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let sink = crate::telemetry::LogSink::spawn(&log_path, "test").unwrap();
        let daemon = async {
            let mut options = RunOptions::by(overlay.clone());
            options.log = Some(sink.clone());
            let signals = Arc::clone(&game.signals);
            let stack = StackWatch::new(config.stack_file.clone());
            let mut session = Session::begin(
                &mut game,
                Some(&config),
                stack,
                &options,
                0,
                signals,
                LeaseHeartbeat::new(),
            )
            .await;
            tokio::select! {
                _ = session.run() => {}
                _ = stop_rx => {}
            }
        };
        let script_side = async {
            let mut rights = routine_rights();
            rights.push(crate::step::Right::AttackPlayer);
            let mut transport =
                fast_transport(ipc.clone(), "scr-str-fight", ClaimMode::Normal, rights);
            let report = run_script(source, &ScriptRunConfig::default(), &mut transport)
                .await
                .unwrap();
            let _ = stop_tx.send(());
            report
        };
        let (_, report) = tokio::join!(daemon, script_side);
        sink.flush();
        let log = decisions(&log_path);
        assert!(
            report.completed,
            "mission choosing 'fight' under ActiveFire must resume after attacker leaves: {report:?}"
        );
        assert!(
            named(&log, "mission_policy_decision")
                .iter()
                .any(|e| e["event"] == "stranger" && e["decision"] == "fight"),
            "expected mission_policy_decision(stranger=fight) in log: {log:?}"
        );
        assert!(
            game.calls.get("activate_module").copied().unwrap_or(0) > 0,
            "on_stranger='fight' with AttackPlayer must engage fitted Railgun: calls={:?}",
            game.calls
        );
        assert_eq!(
            game.calls.get("cast_commit").copied().unwrap_or(0),
            0,
            "on_stranger='fight' must not flee via cast"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[tokio::test(start_paused = true)]
async fn mission_script_policy_handles_mid_step_transitions_and_unlisted_has_odds() {
    let until_s = (now_ms() / 1_000) + 3_600;
    let duel_policy_json = json!({
        "schema": "ghost.duel_policy.v1",
        "valid_until_utc": format!("unix:{until_s}"),
        "pilots": {
            "EasyPilot": {
                "win_p10": 0.95,
                "lose_p90": 0.02,
                "range_policy": [
                    {"max_range_m": 60_000.0, "action": "hold_fire", "lose_p90": 0.02, "leave_lose_p90": 0.40}
                ]
            }
        }
    })
    .to_string();

    let make_overlay_with_policy = |dir: &std::path::Path, config: &mut DaemonConfig| {
        let policy_path = dir.join("duel_policy.json");
        std::fs::write(&policy_path, &duel_policy_json).unwrap();
        let ov_path = dir.join("overlay.toml");
        std::fs::write(
            &ov_path,
            format!("when_attacked = \"leave\"\nduel_policy_path = {policy_path:?}\n"),
        )
        .unwrap();
        config.overlay_path = Some(ov_path.clone());
        config.duel_policy_path = Some(policy_path);
        crate::overlay::load_overlay_from(&ov_path).unwrap()
    };

    // 1. Mid-step stranger arrival on a blocking UnderWay travel step: starts with NO stranger on
    //    grid (policy_suppress_stranger_escape == false at launch), then EasyPilot arrives and
    //    opens fire mid-flight while on_stranger returns "stay". Live AtomicBool prevents gate.rs
    //    from aborting the running step.
    {
        let (dir, mut config) = in_folder("policy_mid_step_stranger_stay");
        let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
        let log_path = dir.join("watch.ndjson");
        let overlay = make_overlay_with_policy(&dir, &mut config);
        let start = [500_000.0, 0.0, 0.0];
        let goal = [500_000.0, 400.0, 0.0];
        let mut game = LeapGame::new(start, goal, 0.0);
        game.later = vec![(1.5, |game| {
            game.players = vec![("EasyPilot", [500_000.0, 200.0, 22_000.0], [0.0; 3])];
            game.attackers = vec!["EasyPilot"];
            game.ship.hull_damage += 26.0;
            game.tell_of_hit("26 from EasyPilot [TAG] - Cutting Laser - Hits");
        })];

        let source = r#"
def stand_ground(ctx):
    if ctx["duel"]["has_odds"] and ctx["duel"]["death_chance"] < 0.1:
        return "stay"
    return "escape"

r = fly(flight(to="point", point=[500000.0, 400.0, 0.0]), on_stranger=stand_ground)
assert r.done, f"mid-step on_stranger='stay' must not be aborted by gate.rs: {r.state} {r.reason} {r.text}"
"#;
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let mut guard_escapes = 0u64;
        let sink = crate::telemetry::LogSink::spawn(&log_path, "test").unwrap();
        let daemon = async {
            let mut options = RunOptions::by(overlay.clone());
            options.log = Some(sink.clone());
            let signals = Arc::clone(&game.signals);
            let stack = StackWatch::new(config.stack_file.clone());
            let mut session = Session::begin(
                &mut game,
                Some(&config),
                stack,
                &options,
                0,
                signals,
                LeaseHeartbeat::new(),
            )
            .await;
            tokio::select! {
                _ = session.run() => {}
                _ = stop_rx => {}
            }
            guard_escapes = session.status.guard_escapes;
        };
        let script_side = async {
            let mut transport =
                fast_transport(ipc.clone(), "scr-mid-stranger", ClaimMode::Normal, routine_rights());
            let report = run_script(source, &ScriptRunConfig::default(), &mut transport)
                .await
                .unwrap();
            let _ = stop_tx.send(());
            report
        };
        let (_, report) = tokio::join!(daemon, script_side);
        sink.flush();
        let log = decisions(&log_path);
        assert!(report.completed, "mid-step stranger arrival script must finish: {report:?}");
        assert_eq!(guard_escapes, 0, "mid-step stranger arrival must not trigger escape");
        assert_eq!(
            game.calls.get("stop").copied().unwrap_or(0),
            0,
            "mid-step on_stranger='stay' must not abort/stop the running travel step: calls={:?}",
            game.calls
        );
        assert!(
            named(&log, "mission_policy_decision")
                .iter()
                .any(|e| e["event"] == "stranger" && e["decision"] == "stay"),
            "expected mission_policy_decision(stranger=stay): {log:?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    // 2. Mid-step sunlight entry on a blocking travel step (starts in shade where on_escape returns
    //    "default", then enters 681 K sunlight mid-step where on_escape switches to "stay"), plus
    //    verifies unlisted UnknownPilot has has_odds == False even with duel_policy.json loaded.
    {
        let (dir, mut config) = in_folder("policy_mid_step_sun_and_unlisted_odds");
        let star_pos = [1.5e10, 0.0, 0.0];
        let shade_start = star_pos;
        let sun_goal = [star_pos[0], 1_000.0, 0.0];
        let mut atlas = ghost_world::Atlas::default();
        let sys = atlas.system_mut(SYS_A);
        sys.record_stars(&[[0.0; 3]], 1_000);
        let mut sunlight = gmind_testgame::Sunlight::of(681.0, shade_start, 350.0);
        sunlight.shades = vec![(shade_start, 200.0)];
        sys.frostline_m = Some(sunlight.frostline_m);
        sys.shades.push(ghost_world::atlas::AtlasShade {
            point: shade_start,
            occluder_ball_id: "shade-0".into(),
            occluder_type_name: "Asteroid".into(),
            external_k: 2.7,
            verified_ms: 1_000,
            notes: String::new(),
        });
        atlas.save(&dir.join("atlas.json")).unwrap();
        config.atlas_path = Some(dir.join("atlas.json"));

        let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
        let log_path = dir.join("watch.ndjson");
        let overlay = make_overlay_with_policy(&dir, &mut config);
        let mut game = LeapGame::new(shade_start, sun_goal, 0.0);
        game.ship.internal_k = 350.0;
        game.sunlight = Some(sunlight);
        game.players = vec![("UnknownPilot", [star_pos[0], 0.0, 35_000.0], [0.0; 3])];

        let source = r#"
def check_unlisted(ctx):
    if ctx["duel"]["has_odds"]:
        return {"action": "stop", "reason": "unlisted pilot must not report has_odds=True"}
    return "stay"

def stay_once_in_sun(ctx):
    if ctx["heat"]["in_sunlight"]:
        return {"action": "stay", "reason": "deliberate sunlit crossing"}
    return "default"

r = fly(
    flight(to="point", point=[15000000000.0, 1000.0, 0.0]),
    on_stranger=check_unlisted,
    on_escape=stay_once_in_sun,
)
assert r.done, f"mid-step on_escape='stay' must survive sunlit entry: {r.state} {r.reason} {r.text}"
"#;
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let mut guard_escapes = 0u64;
        let sink = crate::telemetry::LogSink::spawn(&log_path, "test").unwrap();
        let daemon = async {
            let mut options = RunOptions::by(overlay.clone());
            options.atlas = Some(ghost_world::Atlas::load(&dir.join("atlas.json")).unwrap());
            options.log = Some(sink.clone());
            let signals = Arc::clone(&game.signals);
            let stack = StackWatch::new(config.stack_file.clone());
            let mut session = Session::begin(
                &mut game,
                Some(&config),
                stack,
                &options,
                0,
                signals,
                LeaseHeartbeat::new(),
            )
            .await;
            tokio::select! {
                _ = session.run() => {}
                _ = stop_rx => {}
            }
            guard_escapes = session.status.guard_escapes;
        };
        let script_side = async {
            let mut transport =
                fast_transport(ipc.clone(), "scr-mid-sun", ClaimMode::Normal, routine_rights());
            let report = run_script(source, &ScriptRunConfig::default(), &mut transport)
                .await
                .unwrap();
            let _ = stop_tx.send(());
            report
        };
        let (_, report) = tokio::join!(daemon, script_side);
        sink.flush();
        let log = decisions(&log_path);
        assert!(
            report.completed,
            "mid-step sunlit entry and unlisted has_odds=False check must pass: {report:?}"
        );
        assert_eq!(guard_escapes, 0, "mid-step sunlit entry with on_escape='stay' must not escape");
        assert!(
            named(&log, "mission_policy_decision")
                .iter()
                .any(|e| e["event"] == "escape" && e["decision"] == "stay"),
            "expected transition to escape=stay once in sunlight: {log:?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    // 3. Mid-escape switch to "stay": escape begins first while on_escape returns "default", then
    //    once escape_active is True, on_escape returns "stay" -> active escape clears cleanly and
    //    the mission finishes.
    {
        let (dir, mut config) = in_folder("policy_escape_to_stay_clears");
        let star_pos = [1.5e10, 0.0, 0.0];
        let shade_pt = [star_pos[0], 3_000.0, 0.0];
        let mut atlas = ghost_world::Atlas::default();
        let sys = atlas.system_mut(SYS_A);
        sys.record_stars(&[[0.0; 3]], 1_000);
        let mut sunlight = gmind_testgame::Sunlight::of(681.0, star_pos, 501.0);
        sunlight.shades = vec![(shade_pt, 700.0)];
        sys.frostline_m = Some(sunlight.frostline_m);
        sys.shades.push(ghost_world::atlas::AtlasShade {
            point: shade_pt,
            occluder_ball_id: "shade-0".into(),
            occluder_type_name: "Asteroid".into(),
            external_k: 2.7,
            verified_ms: 1_000,
            notes: String::new(),
        });
        atlas.save(&dir.join("atlas.json")).unwrap();
        config.atlas_path = Some(dir.join("atlas.json"));

        let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
        let log_path = dir.join("watch.ndjson");
        let overlay = LocalOverlay::default();
        let mut game = LeapGame::new(star_pos, [0.0; 3], 0.0);
        game.ship.internal_k = 501.0;
        game.sunlight = Some(sunlight);

        let source = r#"
def abort_escape_once_started(ctx):
    if ctx["escape_active"] or ctx["heat"]["internal_k"] >= 504.0:
        return {"action": "stay", "reason": "taking back control mid-escape"}
    return "default"

r = fly(wait(seconds=3, reason="resume_after_stay", until="timer_elapsed"), on_escape=abort_escape_once_started)
assert r.done, f"switching from active escape to stay must let mission finish: {r.state} {r.reason} {r.text}"
"#;
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let mut guard_escapes = 0u64;
        let sink = crate::telemetry::LogSink::spawn(&log_path, "test").unwrap();
        let daemon = async {
            let mut options = RunOptions::by(overlay.clone());
            options.atlas = Some(ghost_world::Atlas::load(&dir.join("atlas.json")).unwrap());
            options.log = Some(sink.clone());
            let signals = Arc::clone(&game.signals);
            let stack = StackWatch::new(config.stack_file.clone());
            let mut session = Session::begin(
                &mut game,
                Some(&config),
                stack,
                &options,
                0,
                signals,
                LeaseHeartbeat::new(),
            )
            .await;
            tokio::select! {
                _ = session.run() => {}
                _ = stop_rx => {}
            }
            guard_escapes = session.status.guard_escapes;
        };
        let script_side = async {
            let mut transport =
                fast_transport(ipc.clone(), "scr-esc-to-stay", ClaimMode::Normal, routine_rights());
            let report = run_script(source, &ScriptRunConfig::default(), &mut transport)
                .await
                .unwrap();
            let _ = stop_tx.send(());
            report
        };
        let (_, report) = tokio::join!(daemon, script_side);
        sink.flush();
        let log = decisions(&log_path);
        assert!(report.completed, "mid-escape switch to stay must finish: {report:?}");
        assert!(guard_escapes >= 1, "expected escape to start before on_escape switched to stay");
        assert!(
            named(&log, "mission_policy_decision")
                .iter()
                .any(|e| e["event"] == "escape" && e["decision"] == "stay"),
            "expected escape=stay after escape_active: {log:?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    // 4. Reverse mid-step transition: on_escape starts "stay" in 681 K sunlight (so
    //    policy_override_escape == true at launch), then switches back to "default" once
    //    internal_k >= 505 K mid-step -> gate.rs re-arms immediately and EscapeMode takes the
    //    ship to shade instead of leaving the running step permanently blind.
    {
        let (dir, mut config) = in_folder("policy_stay_to_default_rearms");
        let star_pos = [1.5e10, 0.0, 0.0];
        let shade_pt = [star_pos[0], 400.0, 0.0];
        let sun_goal = [star_pos[0], -6_000.0, 0.0];
        let mut atlas = ghost_world::Atlas::default();
        let sys = atlas.system_mut(SYS_A);
        sys.record_stars(&[[0.0; 3]], 1_000);
        let mut sunlight = gmind_testgame::Sunlight::of(681.0, star_pos, 540.0);
        sunlight.grace = 0.72;
        sunlight.shades = vec![(shade_pt, 300.0)];
        sys.frostline_m = Some(sunlight.frostline_m);
        sys.shades.push(ghost_world::atlas::AtlasShade {
            point: shade_pt,
            occluder_ball_id: "shade-0".into(),
            occluder_type_name: "Asteroid".into(),
            external_k: 2.7,
            verified_ms: 1_000,
            notes: String::new(),
        });
        atlas.save(&dir.join("atlas.json")).unwrap();
        config.atlas_path = Some(dir.join("atlas.json"));

        let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
        let log_path = dir.join("watch.ndjson");
        let overlay = LocalOverlay::default();
        let mut game = LeapGame::new(star_pos, sun_goal, 0.0);
        game.ship.internal_k = 540.0;
        game.sunlight = Some(sunlight);

        let source = r#"
def stay_until_hot(ctx):
    if ctx["heat"]["internal_k"] < 548.0:
        return "stay"
    return "default"

# (on its engines, which leave time for the change on the way)
r = fly(flight(to="point", point=[15000000000.0, -6000.0, 0.0], economy=1.0), on_escape=stay_until_hot)
"#;
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let mut guard_escapes = 0u64;
        let sink = crate::telemetry::LogSink::spawn(&log_path, "test").unwrap();
        let daemon = async {
            let mut options = RunOptions::by(overlay.clone());
            options.atlas = Some(ghost_world::Atlas::load(&dir.join("atlas.json")).unwrap());
            options.log = Some(sink.clone());
            let signals = Arc::clone(&game.signals);
            let stack = StackWatch::new(config.stack_file.clone());
            let mut session = Session::begin(
                &mut game,
                Some(&config),
                stack,
                &options,
                0,
                signals,
                LeaseHeartbeat::new(),
            )
            .await;
            tokio::select! {
                _ = session.run() => {}
                _ = stop_rx => {}
            }
            guard_escapes = session.status.guard_escapes;
        };
        let script_side = async {
            let mut transport =
                fast_transport(ipc.clone(), "scr-stay-to-default", ClaimMode::Normal, routine_rights());
            let _ = tokio::time::timeout(
                Duration::from_secs(45),
                run_script(source, &ScriptRunConfig::default(), &mut transport),
            )
            .await;
            let _ = stop_tx.send(());
        };
        tokio::join!(daemon, script_side);
        sink.flush();
        let log = decisions(&log_path);
        assert!(
            guard_escapes >= 1,
            "returning to 'default' mid-step must re-arm thermal safety and escape: guard_escapes={guard_escapes}, log={log:?}"
        );
        assert!(
            named(&log, "mission_policy_decision")
                .iter()
                .any(|e| e["event"] == "escape" && e["decision"] == "default"),
            "expected escape=default transition in log: {log:?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[tokio::test(start_paused = true)]
async fn script_reads_stuck_facts_reports_progress_ends_stuck_gets_ship_safe_and_sends_one_message() {
    let (dir, mut config) = in_folder("script_stuck_end_to_end");
    let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
    let log_path = dir.join("ship.ndjson");
    let overlay = LocalOverlay::default();
    let here = [100_000.0, 0.0, 0.0];
    let shade = [100_000.0, 2_000.0, 0.0];
    let mut game = LeapGame::new(here, shade, 40.0);
    // Start in sunlight (420 K >= sunlit_k, below 500 K overheat so P0 escape does not race
    // the script) with partially depleted capacitor so cooling=false, recharging=true, and
    // calling stuck(...) must fly the ship into the known shade 2 km away.
    game.sun_k = 420.0;
    let mut sunlight = gmind_testgame::Sunlight::of(420.0, here, 320.0);
    sunlight.shades = vec![(shade, 700.0)];
    let mut atlas = ghost_world::Atlas::default();
    let sys = atlas.system_mut(game.system_id());
    sys.record_stars(&[[0.0; 3]], 1_000);
    sys.frostline_m = Some(sunlight.frostline_m);
    sys.shades.push(ghost_world::atlas::AtlasShade {
        point: shade,
        occluder_ball_id: "rock-shade".into(),
        occluder_type_name: "Asteroid".into(),
        external_k: 2.7,
        verified_ms: 1_000,
        notes: String::new(),
    });
    let atlas_path = dir.join("atlas.json");
    atlas.save(&atlas_path).unwrap();
    config.atlas_path = Some(atlas_path);
    game.sunlight = Some(sunlight);
    game.capacitor_mj = 120.0;

    let source = r#"
s = see("ship")
assert isinstance(s["moving"], bool), f"missing moving: {s}"
assert isinstance(s["casting"], bool), f"missing casting: {s}"
assert isinstance(s["cooling"], bool), f"missing cooling: {s}"
assert isinstance(s["recharging"], bool), f"missing recharging: {s}"
assert "hold" in s, f"missing hold summary in see('ship'): {s}"
assert s["moving"] is False, f"expected stationary ship: {s}"
assert s["casting"] is False, f"expected not casting: {s}"
assert s["cooling"] is False, f"sunlit ship must not report cooling: {s}"
assert s["recharging"] is True, f"partially depleted cap must report recharging: {s}"
h = see("hold")
assert "free_m3" in h and "capacity_m3" in h, f"missing hold room: {h}"
progress(mined=2, left=8)
progress({"mined": 2, "left": 8})
if not s["moving"] and not s["casting"]:
    stuck("not moving or casting for 3 checks")
fly(wait(seconds=5, reason="never_reached", until="timer_elapsed"))
"#;

    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let log_sink = crate::telemetry::LogSink::spawn(&log_path, "test").unwrap();
    let daemon_log = log_sink.clone();
    let daemon_atlas = atlas;
    let daemon = async {
        let mut options = RunOptions::by(overlay.clone());
        options.log = Some(daemon_log);
        options.atlas = Some(daemon_atlas);
        let signals = Arc::clone(&game.signals);
        let stack = StackWatch::new(config.stack_file.clone());
        let mut session = Session::begin(
            &mut game,
            Some(&config),
            stack,
            &options,
            0,
            signals,
            LeaseHeartbeat::new(),
        )
        .await;
        tokio::select! {
            _ = session.run() => {}
            _ = stop_rx => {}
        }
        session.state.save().unwrap();
        game.sunlight
            .as_ref()
            .is_some_and(|s| s.shaded(game.position))
    };

    let script_side = async {
        let mut transport = LocalDaemonTransport::new(
            ipc.clone(),
            "scr-stuck-1".to_owned(),
            ClaimMode::Normal,
            routine_rights(),
        );
        let cfg = ScriptRunConfig {
            script_id: "scr-stuck-1".to_owned(),
            ..Default::default()
        };
        let report = run_script(source, &cfg, &mut transport).await.unwrap();
        // Give the daemon time to fly the ship into the known shade 2 km away.
        tokio::time::sleep(Duration::from_secs(60)).await;
        let _ = stop_tx.send(());
        report
    };

    let (ended_in_shade, report) = tokio::join!(daemon, script_side);
    assert!(!report.completed, "stuck script must not report completed: {report:?}");
    assert_eq!(
        report.stuck_reason.as_deref(),
        Some("not moving or casting for 3 checks")
    );
    assert_eq!(report.orders_sent, 0, "steps after stuck() must never run");
    assert_eq!(report.progress.len(), 2);
    assert!(
        matches!(
            report.safe_action.as_deref(),
            Some("seek_shade" | "escape_sunlight")
        ),
        "sunlit stuck ship must get safe: {report:?}"
    );
    assert!(
        ended_in_shade,
        "daemon must actually move the sunlit stuck ship into shade"
    );

    log_sink.flush();
    let raw = std::fs::read_to_string(&log_path).unwrap();
    let records: Vec<Value> = raw
        .lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .collect();
    let progress_events: Vec<&Value> = records
        .iter()
        .filter(|r| r["kind"] == "operation" && r["name"] == "progress_changed")
        .filter(|r| r["payload"]["scope"] == "script")
        .collect();
    assert_eq!(
        progress_events.len(),
        2,
        "expected 2 script progress_changed records, got {progress_events:?}"
    );
    assert_eq!(progress_events[0]["payload"]["counts"]["mined"], json!(2.0));
    assert_eq!(progress_events[0]["payload"]["counts"]["left"], json!(8.0));

    let failed_msgs: Vec<&Value> = records
        .iter()
        .filter(|r| r["kind"] == "decision" && r["name"] == "goal_failed")
        .collect();
    assert_eq!(
        failed_msgs.len(),
        1,
        "dispatcher must get exactly one failure message with the stuck reason: {failed_msgs:?}"
    );
    assert_eq!(failed_msgs[0]["payload"]["reason"], json!("stuck"));
    assert_eq!(
        failed_msgs[0]["payload"]["error"],
        json!("not moving or casting for 3 checks")
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn failed_script_order_followed_by_stuck_emits_single_goal_failed_with_both_reasons() {
    // Case 1: failed fly() followed by stuck() emits EXACTLY ONE goal_failed holding BOTH the
    // failed order's reason code (way_blocked) and the script's own stuck reason text.
    let (dir, config) = in_folder("script_failed_order_then_stuck");
    let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
    let log_path = dir.join("ship.ndjson");
    let overlay = LocalOverlay::default();
    let here = [100_000.0, 0.0, 0.0];
    let target = [102_000.0, 0.0, 0.0];
    let mut game = LeapGame::new(here, target, 40.0);

    let source = r#"
r = fly(flight(to="point", point=[500000000.0, 0.0, 0.0]))
assert not r.done, f"expected range refusal/failure: {r.state} {r.reason}"
stuck(f"cannot reach target: {r.reason}: {r.text}")
"#;

    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let log_sink = crate::telemetry::LogSink::spawn(&log_path, "test").unwrap();
    let daemon_log = log_sink.clone();
    let daemon = async {
        let mut options = RunOptions::by(overlay.clone());
        options.log = Some(daemon_log);
        let signals = Arc::clone(&game.signals);
        let stack = StackWatch::new(config.stack_file.clone());
        let mut session = Session::begin(
            &mut game,
            Some(&config),
            stack,
            &options,
            0,
            signals,
            LeaseHeartbeat::new(),
        )
        .await;
        tokio::select! {
            _ = session.run() => {}
            _ = stop_rx => {}
        }
        session.state.save().unwrap();
    };
    let script_side = async {
        let mut transport = LocalDaemonTransport::new(
            ipc.clone(),
            "scr-fail-stuck".to_owned(),
            ClaimMode::Normal,
            routine_rights(),
        );
        let cfg = ScriptRunConfig {
            script_id: "scr-fail-stuck".to_owned(),
            ..Default::default()
        };
        let report = run_script(source, &cfg, &mut transport).await.unwrap();
        tokio::time::sleep(Duration::from_millis(120)).await;
        let _ = stop_tx.send(());
        report
    };
    let (_, report) = tokio::join!(daemon, script_side);
    assert!(!report.completed);
    assert!(
        report
            .stuck_reason
            .as_deref()
            .is_some_and(|s| s.contains("cannot reach target:") && s.contains("way_blocked")),
        "{report:?}"
    );
    log_sink.flush();
    let raw = std::fs::read_to_string(&log_path).unwrap();
    let failed_msgs: Vec<Value> = raw
        .lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .filter(|r| r["kind"] == "decision" && r["name"] == "goal_failed")
        .collect();
    assert_eq!(
        failed_msgs.len(),
        1,
        "failed order + stuck() must emit exactly 1 goal_failed (not 2): {failed_msgs:?}"
    );
    assert_eq!(failed_msgs[0]["payload"]["reason"], json!("way_blocked"));
    assert_eq!(failed_msgs[0]["payload"]["stuck"], json!(true));
    assert!(
        failed_msgs[0]["payload"]["error"]
            .as_str()
            .is_some_and(|s| s.contains("cannot reach target:")),
        "{failed_msgs:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);

    // Case 2: failed fly() followed by raise RuntimeError (no stuck()) still flushes 1 goal_failed
    // on Release so existing scripts keep reporting failure once.
    let (dir2, config2) = in_folder("script_failed_order_then_raise");
    let ipc2 = ScriptIpcPaths::from_status_file(&config2.status_file);
    let log_path2 = dir2.join("ship.ndjson");
    let mut game2 = LeapGame::new(here, target, 40.0);
    // Also verify zero-fuel ship reports recharging=False even when capacitor is below capacity.
    game2.capacitor_mj = 120.0;
    game2.fuel_kg = 0.0;

    let source2 = r#"
s = see("ship")
assert s["recharging"] is False, f"zero-fuel ship must not report recharging: {s}"
r = fly(flight(to="point", point=[500000000.0, 0.0, 0.0]))
if not r.done:
    raise RuntimeError(f"{r.reason}: {r.text}")
"#;
    let (stop_tx2, stop_rx2) = oneshot::channel::<()>();
    let log_sink2 = crate::telemetry::LogSink::spawn(&log_path2, "test").unwrap();
    let daemon_log2 = log_sink2.clone();
    let daemon2 = async {
        let mut options = RunOptions::by(overlay.clone());
        options.log = Some(daemon_log2);
        let signals = Arc::clone(&game2.signals);
        let stack = StackWatch::new(config2.stack_file.clone());
        let mut session = Session::begin(
            &mut game2,
            Some(&config2),
            stack,
            &options,
            0,
            signals,
            LeaseHeartbeat::new(),
        )
        .await;
        tokio::select! {
            _ = session.run() => {}
            _ = stop_rx2 => {}
        }
        session.state.save().unwrap();
    };
    let script_side2 = async {
        let mut transport = LocalDaemonTransport::new(
            ipc2.clone(),
            "scr-fail-raise".to_owned(),
            ClaimMode::Normal,
            routine_rights(),
        );
        let cfg = ScriptRunConfig {
            script_id: "scr-fail-raise".to_owned(),
            ..Default::default()
        };
        let report = run_script(source2, &cfg, &mut transport).await.unwrap();
        tokio::time::sleep(Duration::from_millis(120)).await;
        let _ = stop_tx2.send(());
        report
    };
    let (_, report2) = tokio::join!(daemon2, script_side2);
    assert!(report2.error.is_some(), "{report2:?}");
    log_sink2.flush();
    let raw2 = std::fs::read_to_string(&log_path2).unwrap();
    let failed_msgs2: Vec<Value> = raw2
        .lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .filter(|r| r["kind"] == "decision" && r["name"] == "goal_failed")
        .collect();
    assert_eq!(
        failed_msgs2.len(),
        1,
        "failed order + raise RuntimeError must still emit 1 goal_failed on Release: {failed_msgs2:?}"
    );
    assert_eq!(failed_msgs2[0]["payload"]["reason"], json!("way_blocked"));
    let _ = std::fs::remove_dir_all(&dir2);
}

#[tokio::test(start_paused = true)]
async fn script_fly_max_shell_injuries_option_controls_injury_budget_without_extra_rights() {
    // 1. JSON mission wrapper forwards max_shell_injuries to fly(...) and negative values fail.
    let wrap_dir = temp_dir("script_max_shell_wrap");
    let json_path = wrap_dir.join("m.json");
    std::fs::write(
        &json_path,
        r#"{"format": 1, "max_shell_injuries": 10.0, "steps": [{"do": "flight", "to": "shade"}]}"#,
    )
    .unwrap();
    let (wrapped_src, wrapped_args) = load_script_or_json(&json_path).unwrap();
    assert!(
        wrapped_src.contains("max_shell_injuries=args[\"max_shell_injuries\"]"),
        "{wrapped_src}"
    );
    assert_eq!(wrapped_args["max_shell_injuries"], json!(10.0));
    let _ = std::fs::remove_dir_all(&wrap_dir);

    let bad_mission = crate::mission::parse_mission_doc_str(
        r#"{"format": 1, "max_shell_injuries": -1.0, "steps": [{"do": "flight", "to": "shade"}]}"#,
    );
    assert!(
        bad_mission.is_err() && format!("{:#}", bad_mission.unwrap_err()).contains("max_shell_injuries")
    );

    // 2. End-to-end Python script calling fly(..., max_shell_injuries=0) vs max_shell_injuries=10
    //    with empty allow_rights (no extra permissions needed).
    let star_away = 1.5e10_f64;
    let start = [star_away, 0.0, 0.0];
    let goal = [star_away + 260_000.0, 0.0, 0.0];
    async fn run_script_budget(
        start: Vec3,
        goal: Vec3,
        tag: &str,
        max_inj: f64,
    ) -> (bool, bool, bool, String, Vec<Value>) {
        use gmind_testgame::Sunlight;

        let (dir, mut config) = in_folder(&format!("script_inj_{tag}"));
        let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
        ipc.ensure_dirs().unwrap();
        let mut sunlight = Sunlight::of(673.0, start, 20.0);
        sunlight.shades = vec![(start, 700.0), (goal, 700.0)];
        let mut atlas = ghost_world::Atlas::default();
        let sys = atlas.system_mut(SYS_A);
        sys.record_stars(&[[0.0; 3]], 1_000);
        sys.frostline_m = Some(sunlight.frostline_m);
        for (i, pt) in [start, goal].into_iter().enumerate() {
            sys.shades.push(ghost_world::atlas::AtlasShade {
                point: pt,
                occluder_ball_id: format!("rock-{i}"),
                occluder_type_name: "Asteroid".into(),
                external_k: 2.7,
                verified_ms: 1_000,
                notes: String::new(),
            });
        }
        atlas.save(&dir.join("atlas.json")).unwrap();
        config.atlas_path = Some(dir.join("atlas.json"));

        let mut game = LeapGame::new(start, goal, 0.0);
        game.set_leap_speed(2_110.0);
        (game.ship.internal_k, game.sunlight) = (20.0, Some(sunlight));
        game.may_wait_s = f64::INFINITY;
        let log_path = dir.join("events.ndjson");
        let sink = crate::telemetry::LogSink::spawn(&log_path, "test").unwrap();
        let mut options = RunOptions::by(LocalOverlay::default());
        options.atlas = Some(atlas);
        options.log = Some(sink.clone());
        options.poll_interval = Duration::from_millis(200);
        let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
        let source = format!(
            "r = fly([{{\"do\": \"flight\", \"to\": \"point\", \"point\": [{}, {}, {}]}}], max_shell_injuries={})\n",
            goal[0], goal[1], goal[2], max_inj
        );
        let daemon = async {
            let signals = Arc::clone(&game.signals);
            let stack = StackWatch::new(config.stack_file.clone());
            let mut session = Session::begin(
                &mut game,
                Some(&config),
                stack,
                &options,
                0,
                signals,
                LeaseHeartbeat::new(),
            )
            .await;
            tokio::select! {
                _ = session.run() => {}
                _ = stop_rx => {}
            }
        };
        let mut script_ok = false;
        let mut script_diag = String::new();
        let script_side = async {
            let mut transport =
                fast_transport(ipc.clone(), &format!("scr-{tag}"), ClaimMode::Normal, vec![]);
            match tokio::time::timeout(
                Duration::from_secs(400),
                run_script(&source, &ScriptRunConfig::default(), &mut transport),
            )
            .await
            {
                Ok(Ok(res)) => {
                    script_ok = res.completed
                        && !res.outcomes.is_empty()
                        && res.outcomes.iter().all(|o| o.done);
                    script_diag = format!("{res:?}");
                }
                Ok(Err(e)) => {
                    script_diag = format!("run_script error: {e:#}");
                }
                Err(_) => {
                    script_diag = "run_script timeout".into();
                }
            }
            let _ = stop_tx.send(());
        };
        tokio::join!(daemon, script_side);
        sink.flush();
        let log = decisions(&log_path);
        let _ = std::fs::remove_dir_all(&dir);
        let reached = norm(sub(game.position, goal)) <= 1_000.0;
        (script_ok, reached, game.flown_from.is_empty(), script_diag, log)
    }

    let (ok0, reached0, stayed0, diag0, log0) = run_script_budget(start, goal, "zero", 0.0).await;
    assert!(
        !ok0 && !reached0 && stayed0,
        "max_shell_injuries=0 script must be refused in shade (diag={diag0})"
    );
    assert!(
        named(&log0, "flight_plan")
            .first()
            .and_then(|p| p["expected_shell_injuries"].as_f64())
            .is_some_and(|v| v > 0.0),
        "flight_plan must report expected_shell_injuries (diag={diag0}): {log0:?}"
    );

    let (ok10, reached10, _, diag10, log10) = run_script_budget(start, goal, "ten", 10.0).await;
    assert!(
        ok10 && reached10,
        "max_shell_injuries=10 script with empty allow_rights must fly and reach goal (diag={diag10}): {log10:?}"
    );

    // 3. Session rejects negative max_shell_injuries on ScriptRequest::Fly with invalid_step.
    let (dir_neg, cfg_neg) = in_folder("script_inj_neg");
    let mut game_neg = LeapGame::new(start, goal, 0.0);
    let mut session_neg = begin(&mut game_neg, &cfg_neg, &LocalOverlay::default()).await;
    let tick_neg = session_neg.observe().await.unwrap().expect("tick");
    let (neg_resp, _) = session_neg
        .handle_script_request(
            ScriptRequest::Fly {
                script_id: "s-neg".into(),
                claim_seq: None,
                order_id: "ord-neg".into(),
                steps: parse_mission_str(r#"[{"do": "flight", "to": "shade"}]"#).unwrap(),
                requires: Default::default(),
                when_attacked: None,
                max_death_chance: None, raider_outlook_s: None, loot_kills: None, max_gear_loss_chance: None,
                avoid_zones: vec![],
                override_escape: false,
        shield_on_failure: false,
                fuel_reserve_kg: None,
                return_casts: None,
                max_shell_injuries: Some(-2.0),
                on_stranger: None,
                on_escape: None,
                check_in_every_s: None,
                stuck_after_check_ins: None,
        switch_wait_s: None,
        max_online_leaps: None,
                allow_rights: vec![],
                mode: ClaimMode::Normal,
            },
            &tick_neg.world,
        )
        .await;
    assert!(
        matches!(neg_resp, ScriptResponse::Outcome { ref outcome, .. } if outcome.state == OrderState::Refused && outcome.reason == "invalid_step"),
        "negative max_shell_injuries must be refused: {neg_resp:?}"
    );
    let _ = std::fs::remove_dir_all(&dir_neg);
}

#[derive(Debug)]
struct RecordingCheckInResponder {
    reports: Arc<std::sync::Mutex<Vec<crate::script_ipc::CheckInReport>>>,
    reply: std::sync::Mutex<Option<std::result::Result<Option<crate::script_ipc::CheckInReply>, String>>>,
}

impl RecordingCheckInResponder {
    fn new(reply: std::result::Result<Option<crate::script_ipc::CheckInReply>, String>) -> Self {
        Self {
            reports: Arc::new(std::sync::Mutex::new(Vec::new())),
            reply: std::sync::Mutex::new(Some(reply)),
        }
    }
}

impl gmind_spec::run_options::CheckInResponder for RecordingCheckInResponder {
    fn check_in<'a>(
        &'a self,
        report: crate::script_ipc::CheckInReport,
    ) -> std::pin::Pin<
        Box<
            dyn std::future::Future<
                    Output = anyhow::Result<Option<crate::script_ipc::CheckInReply>>,
                > + Send
                + 'a,
        >,
    > {
        self.reports.lock().unwrap().push(report);
        let res = self
            .reply
            .lock()
            .unwrap()
            .clone()
            .unwrap_or(Ok(None));
        Box::pin(async move {
            match res {
                Ok(v) => Ok(v),
                Err(msg) => anyhow::bail!("{msg}"),
            }
        })
    }
}

#[tokio::test(start_paused = true)]
async fn coordinator_check_in_ends_stuck_safely_and_continues_without_answer() {
    // Part 1: Coordinator mission using the REAL 2-minute (120 s) default cadence and 3-check-in
    // default stuck threshold (None/None) ends as stuck after 3 flat check-ins on a zero-fuel
    // hull whose capacitor is pinned at 100 MJ and flies the sunlit ship physically into shade.
    let (dir, mut config) = in_folder("check_in_stuck_safe");
    let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
    let log_path = dir.join("ship.ndjson");
    let here = [100_000.0, 0.0, 0.0];
    let shade = [100_000.0, 2_000.0, 0.0];
    let mut inner = LeapGame::new(here, shade, 40.0);
    // Sunlit (420 K > sunlit_k 200 K) so the ship is unshaded and Timer 1 stuck recovery flies
    // it to shade, while below overheat_at (500 K) so thermal escape does not preempt check-ins.
    inner.sun_k = 420.0;
    let mut sun = gmind_testgame::Sunlight::of(420.0, here, 320.0);
    sun.shades = vec![(shade, 700.0)];
    let mut atlas = ghost_world::Atlas::default();
    let sys = atlas.system_mut(inner.system_id());
    sys.record_stars(&[[0.0; 3]], 1_000);
    sys.frostline_m = Some(sun.frostline_m);
    sys.record_verified_shade(ghost_world::AtlasShade {
        point: shade,
        occluder_ball_id: "rock-shade".into(),
        occluder_type_name: "Asteroid".into(),
        external_k: 2.7,
        verified_ms: 1_700_000_000_000,
        notes: "test shade".into(),
    });
    let atlas_path = dir.join("atlas.json");
    atlas.save(&atlas_path).unwrap();
    config.atlas_path = Some(atlas_path);
    inner.sunlight = Some(sun);
    inner.capacitor_mj = 100.0;
    inner.fuel_kg = 0.0; // zero fuel -> RechargeCap is not a planned wait
    let signals = Arc::clone(&inner.signals);
    let mut game = StalledTravelClient {
        inner,
        stalled_dest: [1e12, 1e12, 1e12],
        stalled_flight: false,
        slow_capacitor: Some((100.0, Instant::now())),
    };

    let responder = Arc::new(RecordingCheckInResponder::new(Ok(Some(
        crate::script_ipc::CheckInReply::CarryOn,
    ))));
    let reports_ref = Arc::clone(&responder.reports);

    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let log_sink = crate::telemetry::LogSink::spawn(&log_path, "test").unwrap();
    let daemon_log = log_sink.clone();
    let daemon = async {
        let mut options = RunOptions::by(LocalOverlay::default());
        options.log = Some(daemon_log);
        options.atlas = Some(atlas);
        options.check_in = Some(responder);
        let stack = StackWatch::new(config.stack_file.clone());
        let mut session = Session::begin(
            &mut game,
            Some(&config),
            stack,
            &options,
            0,
            signals,
            LeaseHeartbeat::new(),
        )
        .await;
        tokio::select! {
            _ = session.run() => {}
            _ = stop_rx => {}
        }
        session.state.save().unwrap();
        session.state
    };
    let client_side = async {
        let fly = ScriptRequest::Fly {
            script_id: "remote:npub1coord:job-stuck".into(),
            claim_seq: None,
            order_id: "remote:npub1coord:job-stuck#1".into(),
            steps: crate::step::parse_mission_str(r#"[{"do": "recharge", "to": 240.0}]"#).unwrap(),
            requires: Default::default(),
            when_attacked: None,
            max_death_chance: None, raider_outlook_s: None, loot_kills: None, max_gear_loss_chance: None,
            avoid_zones: Vec::new(),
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
            allow_rights: routine_rights(),
            mode: ClaimMode::Normal,
        };
        let resp = ipc
            .round_trip("ci-stuck-fly", fly, Duration::from_secs(10))
            .await
            .unwrap();
        assert!(matches!(resp, ScriptResponse::Accepted { .. }), "{resp:?}");
        // Report flat remaining work (42.0) that never drops across the default 3 check-ins (2 min each).
        let prog = ScriptRequest::Progress {
            script_id: "remote:npub1coord:job-stuck".into(),
            claim_seq: None,
            counts: std::collections::BTreeMap::from([("left".to_owned(), 42.0)]),
        };
        let presp = ipc
            .round_trip("ci-stuck-prog", prog, Duration::from_secs(5))
            .await
            .unwrap();
        assert!(matches!(presp, ScriptResponse::ProgressOk { .. }), "{presp:?}");

        let deadline = Instant::now() + Duration::from_secs(600);
        let mut poll_seq = 0u64;
        let outcome = loop {
            poll_seq += 1;
            let poll = ScriptRequest::Poll {
                script_id: "remote:npub1coord:job-stuck".into(),
                claim_seq: None,
                order_id: "remote:npub1coord:job-stuck#1".into(),
            };
            match ipc
                .round_trip(&format!("ci-poll-{poll_seq}"), poll, Duration::from_secs(5))
                .await
                .unwrap()
            {
                ScriptResponse::Outcome { outcome, .. } => break outcome,
                ScriptResponse::Pending { .. } => {
                    if Instant::now() >= deadline {
                        let log_text = std::fs::read_to_string(&log_path).unwrap_or_default();
                        let reps = reports_ref.lock().unwrap().clone();
                        panic!("timed out waiting for stuck outcome; reports={reps:?}\nlog={log_text}");
                    }
                    tokio::time::sleep(Duration::from_secs(10)).await;
                }
                other => panic!("unexpected poll response: {other:?}"),
            }
        };
        // Give the daemon virtual time to fly the sunlit ship 2 km into shade after stuck termination.
        tokio::time::sleep(Duration::from_secs(90)).await;
        let _ = stop_tx.send(());
        outcome
    };
    let (_state, outcome) = tokio::join!(daemon, client_side);
    assert!(!outcome.done);
    assert_eq!(outcome.reason, "stuck", "{outcome:?}");
    assert!(outcome.text.contains("3 check-ins"), "{outcome:?}");
    assert!(
        game.inner
            .sunlight
            .as_ref()
            .is_some_and(|s| s.shaded(game.inner.position))
            || norm(sub(game.inner.position, shade)) < 800.0,
        "ship must move to shade after Timer 1 stuck termination: pos={:?}",
        game.inner.position
    );
    let sent_reports = reports_ref.lock().unwrap().clone();
    assert_eq!(
        sent_reports.len(),
        3,
        "expected 3 coordinator check-ins (baseline left=42 at 120s, flat=1 at 240s, flat=2 at 360s) before stuck at 480s: {sent_reports:?}"
    );
    assert!(sent_reports.iter().all(|r| r.remaining == Some(42.0) && r.check_in_every_s == 120.0 && r.stuck_after_check_ins == 3));
    log_sink.flush();
    let raw = std::fs::read_to_string(&log_path).unwrap();
    let failed_msgs: Vec<Value> = raw
        .lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .filter(|r| r["kind"] == "decision" && r["name"] == "goal_failed")
        .collect();
    assert_eq!(failed_msgs.len(), 1, "{failed_msgs:?}");
    assert_eq!(failed_msgs[0]["payload"]["reason"], json!("stuck"));
    assert_eq!(failed_msgs[0]["payload"]["stuck"], json!(true));
    let _ = std::fs::remove_dir_all(&dir);

    // Part 2: Coordinator gives no answer (error) during a planned wait (recharging with fuel) ->
    // check-ins report wait_until_ms, log answered=false, and the mission finishes cleanly as Done.
    let (dir2, config2) = in_folder("check_in_no_answer_planned_wait");
    let ipc2 = ScriptIpcPaths::from_status_file(&config2.status_file);
    let log_path2 = dir2.join("ship.ndjson");
    let mut game2 = LeapGame::new(shade, [shade[0], shade[1] + 1_000.0, 0.0], 40.0);
    game2.capacitor_mj = 100.0;
    game2.fuel_kg = 500.0; // fuel aboard -> RechargeCap is a planned wait with stated end time
    let silent_responder = Arc::new(RecordingCheckInResponder::new(Err(
        "coordinator unreachable".to_owned(),
    )));
    let silent_reports = Arc::clone(&silent_responder.reports);

    let (stop_tx2, stop_rx2) = oneshot::channel::<()>();
    let log_sink2 = crate::telemetry::LogSink::spawn(&log_path2, "test").unwrap();
    let daemon_log2 = log_sink2.clone();
    let daemon2 = async {
        let mut options = RunOptions::by(LocalOverlay::default());
        options.log = Some(daemon_log2);
        options.check_in = Some(silent_responder);
        let signals = Arc::clone(&game2.signals);
        let stack = StackWatch::new(config2.stack_file.clone());
        let mut session = Session::begin(
            &mut game2,
            Some(&config2),
            stack,
            &options,
            0,
            signals,
            LeaseHeartbeat::new(),
        )
        .await;
        tokio::select! {
            _ = session.run() => {}
            _ = stop_rx2 => {}
        }
        session.state.save().unwrap();
    };
    let client_side2 = async {
        let fly = ScriptRequest::Fly {
            script_id: "remote:npub1coord:job-wait".into(),
            claim_seq: None,
            order_id: "remote:npub1coord:job-wait#1".into(),
            steps: crate::step::parse_mission_str(r#"[{"do": "recharge", "to": 140.0}]"#).unwrap(),
            requires: Default::default(),
            when_attacked: None,
            max_death_chance: None, raider_outlook_s: None, loot_kills: None, max_gear_loss_chance: None,
            avoid_zones: Vec::new(),
            override_escape: false,
        shield_on_failure: false,
            fuel_reserve_kg: None,
            return_casts: None,
            max_shell_injuries: None,
            on_stranger: None,
            on_escape: None,
            check_in_every_s: Some(3.0),
            stuck_after_check_ins: Some(2),
            switch_wait_s: None,
        max_online_leaps: None,
            allow_rights: routine_rights(),
            mode: ClaimMode::Normal,
        };
        let resp = ipc2
            .round_trip("ci-wait-fly", fly, Duration::from_secs(10))
            .await
            .unwrap();
        assert!(matches!(resp, ScriptResponse::Accepted { .. }), "{resp:?}");

        let deadline = Instant::now() + Duration::from_secs(60);
        let mut poll_seq = 0u64;
        let outcome = loop {
            poll_seq += 1;
            let poll = ScriptRequest::Poll {
                script_id: "remote:npub1coord:job-wait".into(),
                claim_seq: None,
                order_id: "remote:npub1coord:job-wait#1".into(),
            };
            match ipc2
                .round_trip(&format!("ci-wait-poll-{poll_seq}"), poll, Duration::from_secs(5))
                .await
                .unwrap()
            {
                ScriptResponse::Outcome { outcome, .. } => break outcome,
                ScriptResponse::Pending { .. } => {
                    assert!(Instant::now() < deadline, "timed out waiting for planned wait completion");
                    tokio::time::sleep(Duration::from_secs(2)).await;
                }
                other => panic!("unexpected poll response: {other:?}"),
            }
        };
        tokio::time::sleep(Duration::from_secs(1)).await;
        let _ = stop_tx2.send(());
        outcome
    };
    let (_, outcome2) = tokio::join!(daemon2, client_side2);
    assert!(outcome2.done, "planned wait with silent coordinator must finish as Done: {outcome2:?}");
    let wait_reports = silent_reports.lock().unwrap().clone();
    assert!(
        wait_reports.len() >= 3,
        "expected >= 3 check-ins during 20 s planned wait (every 3 s), got {wait_reports:?}"
    );
    assert!(
        wait_reports.iter().any(|r| r.wait_until_ms.is_some() && r.remaining.is_none()),
        "planned wait check-ins must report wait_until_ms instead of remaining: {wait_reports:?}"
    );
    assert!(wait_reports.iter().all(|r| r.flat_check_ins == 0));

    // Part 2b: Slow progress (passive 2 MJ/s recharge across 5+ check-ins with stuck_after=2)
    // is never ended as stuck and finishes cleanly as Done even when coordinator gives Ok(None).
    let (dir_slow, config_slow) = in_folder("check_in_slow_progress");
    let ipc_slow = ScriptIpcPaths::from_status_file(&config_slow.status_file);
    let mut game_slow = LeapGame::new(shade, [shade[0], shade[1] + 1_000.0, 0.0], 40.0);
    game_slow.capacitor_mj = 100.0;
    game_slow.fuel_kg = 0.0;
    let slow_responder = Arc::new(RecordingCheckInResponder::new(Ok(None)));
    let slow_reports = Arc::clone(&slow_responder.reports);
    let (stop_tx_s, stop_rx_s) = oneshot::channel::<()>();
    let daemon_slow = async {
        let mut options = RunOptions::by(LocalOverlay::default());
        options.check_in = Some(slow_responder);
        let signals = Arc::clone(&game_slow.signals);
        let stack = StackWatch::new(config_slow.stack_file.clone());
        let mut session = Session::begin(
            &mut game_slow,
            Some(&config_slow),
            stack,
            &options,
            0,
            signals,
            LeaseHeartbeat::new(),
        )
        .await;
        tokio::select! {
            _ = session.run() => {}
            _ = stop_rx_s => {}
        }
        session.state.save().unwrap();
    };
    let client_slow = async {
        let fly = ScriptRequest::Fly {
            script_id: "remote:npub1coord:job-slow".into(),
            claim_seq: None,
            order_id: "remote:npub1coord:job-slow#1".into(),
            steps: crate::step::parse_mission_str(r#"[{"do": "recharge", "to": 120.0}]"#).unwrap(),
            requires: Default::default(),
            when_attacked: None,
            max_death_chance: None, raider_outlook_s: None, loot_kills: None, max_gear_loss_chance: None,
            avoid_zones: Vec::new(),
            override_escape: false,
        shield_on_failure: false,
            fuel_reserve_kg: None,
            return_casts: None,
            max_shell_injuries: None,
            on_stranger: None,
            on_escape: None,
            check_in_every_s: Some(2.0),
            stuck_after_check_ins: Some(2),
            switch_wait_s: None,
        max_online_leaps: None,
            allow_rights: routine_rights(),
            mode: ClaimMode::Normal,
        };
        let resp = ipc_slow
            .round_trip("ci-slow-fly", fly, Duration::from_secs(10))
            .await
            .unwrap();
        assert!(matches!(resp, ScriptResponse::Accepted { .. }), "{resp:?}");
        let deadline = Instant::now() + Duration::from_secs(30);
        let mut poll_seq = 0u64;
        let outcome = loop {
            poll_seq += 1;
            let poll = ScriptRequest::Poll {
                script_id: "remote:npub1coord:job-slow".into(),
                claim_seq: None,
                order_id: "remote:npub1coord:job-slow#1".into(),
            };
            match ipc_slow
                .round_trip(&format!("ci-slow-poll-{poll_seq}"), poll, Duration::from_secs(5))
                .await
                .unwrap()
            {
                ScriptResponse::Outcome { outcome, .. } => break outcome,
                ScriptResponse::Pending { .. } => {
                    assert!(Instant::now() < deadline, "timed out waiting for slow progress completion");
                    tokio::time::sleep(Duration::from_secs(2)).await;
                }
                other => panic!("unexpected poll response: {other:?}"),
            }
        };
        let _ = stop_tx_s.send(());
        outcome
    };
    let (_, outcome_slow) = tokio::join!(daemon_slow, client_slow);
    assert!(outcome_slow.done, "slow progress must never trip stuck: {outcome_slow:?}");
    let slow_reps = slow_reports.lock().unwrap().clone();
    assert!(slow_reps.len() >= 3, "expected >= 3 check-ins during slow progress: {slow_reps:?}");
    assert!(slow_reps.iter().all(|r| r.flat_check_ins == 0), "{slow_reps:?}");
    let _ = std::fs::remove_dir_all(&dir_slow);

    // Part 3: Mission JSON check-in override parsing & validation.
    let parsed = crate::mission::parse_mission_doc_str(
        r#"{"format": 1, "check_in_every_s": 45.0, "stuck_after_check_ins": 5, "steps": [{"do": "flight", "to": "shade"}]}"#,
    )
    .unwrap();
    assert_eq!(parsed.check_in_every_s, Some(45.0));
    assert_eq!(parsed.stuck_after_check_ins, Some(5));
    assert!(
        crate::mission::parse_mission_doc_str(
            r#"{"format": 1, "check_in_every_s": 0.0, "steps": [{"do": "flight", "to": "shade"}]}"#,
        )
        .is_err()
    );
    assert!(
        crate::mission::parse_mission_doc_str(
            r#"{"format": 1, "stuck_after_check_ins": 0, "steps": [{"do": "flight", "to": "shade"}]}"#,
        )
        .is_err()
    );
    let _ = std::fs::remove_dir_all(&dir2);
}

struct StalledTravelClient {
    inner: LeapGame,
    stalled_dest: [f64; 3],
    stalled_flight: bool,
    slow_capacitor: Option<(f64, Instant)>,
}

impl gmind_client::GhostClient for StalledTravelClient {
    type Beside = <LeapGame as gmind_client::GhostClient>::Beside;

    async fn beside(&self) -> anyhow::Result<Self::Beside> {
        self.inner.beside().await
    }

    async fn call(&mut self, command: &str, params: Value) -> anyhow::Result<Value> {
        if command == "fly_to"
            && let (Some(x), Some(y), Some(z)) = (
                params["x"].as_f64(),
                params["y"].as_f64(),
                params["z"].as_f64(),
            )
        {
            if norm(sub([x, y, z], self.stalled_dest)) < 50_000.0 {
                // Simulate a ship pinned against an obstacle during a delegated travel step:
                // fly_to is accepted and speed reads > 0 so travel stays inside MachineWork::beside,
                // while position never advances toward far_dest.
                self.stalled_flight = true;
                return Ok(json!({"ok": true}));
            }
            self.stalled_flight = false;
        } else if command == "stop" {
            self.stalled_flight = false;
        }
        let mut res = self.inner.call(command, params).await?;
        if self.stalled_flight {
            if command == "get_ship_state" {
                res["speed"] = json!(5.0);
            } else if command == "get_flight_input" {
                res["guided"]["flight"] = json!("fly_to");
            }
        }
        if command == "get_vitals"
            && let Some((base, started)) = self.slow_capacitor
        {
            let cap = (base + started.elapsed().as_secs_f64() * 0.1).min(239.0);
            res["capacitor"] = json!(cap);
        }
        Ok(res)
    }

    async fn call_batch(
        &mut self,
        commands: &[(&str, Value)],
    ) -> anyhow::Result<Vec<anyhow::Result<Value>>> {
        let mut out = self.inner.call_batch(commands).await?;
        for ((cmd, _), res) in commands.iter().zip(out.iter_mut()) {
            if let Ok(val) = res {
                if self.stalled_flight {
                    if *cmd == "get_ship_state" {
                        val["speed"] = json!(5.0);
                    } else if *cmd == "get_flight_input" {
                        val["guided"]["flight"] = json!("fly_to");
                    }
                }
                if *cmd == "get_vitals"
                    && let Some((base, started)) = self.slow_capacitor
                {
                    let cap = (base + started.elapsed().as_secs_f64() * 0.1).min(239.0);
                    val["capacitor"] = json!(cap);
                }
            }
        }
        Ok(out)
    }

    async fn try_claim(&mut self, controller_id: &str, ttl_seconds: u32) -> anyhow::Result<Value> {
        self.inner.try_claim(controller_id, ttl_seconds).await
    }

    async fn release(&mut self) -> anyhow::Result<()> {
        self.inner.release().await
    }

    async fn wait_event(
        &mut self,
        names: &[&str],
        timeout: Duration,
    ) -> anyhow::Result<Option<Value>> {
        self.inner.wait_event(names, timeout).await
    }

    fn kept(&mut self) -> Option<gmind_client::KeptGuard<'_>> {
        self.inner.kept()
    }

    fn since_landing(&self) -> Option<Duration> {
        self.inner.since_landing()
    }

    fn recent_events(&self, name: &str, within: Duration) -> Option<Vec<Value>> {
        self.inner.recent_events(name, within)
    }

    fn set_harmless(&self, ships: std::collections::HashSet<String>) {
        self.inner.set_harmless(ships);
    }

    fn is_in_front(&self) -> Option<bool> {
        self.inner.is_in_front()
    }

    fn holds_lease(&self) -> bool {
        self.inner.holds_lease()
    }
}

#[tokio::test(start_paused = true)]
async fn coordinator_check_in_aborts_stalled_delegated_travel_inside_beside_and_flies_to_shade() {
    let (dir, mut config) = in_folder("check_in_delegated_travel_stuck");
    let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
    let log_path = dir.join("ship.ndjson");
    let here = [100_000.0, 0.0, 0.0];
    let shade = [100_000.0, 2_000.0, 0.0];
    let far_dest = [100_000.0, 200_000.0, 0.0];

    let mut inner = LeapGame::new(here, shade, 40.0);
    inner.sun_k = 420.0;
    let mut sun = gmind_testgame::Sunlight::of(420.0, here, 320.0);
    sun.shades = vec![(shade, 700.0)];
    let mut atlas = ghost_world::Atlas::default();
    let sys = atlas.system_mut(inner.system_id());
    sys.record_stars(&[[0.0; 3]], 1_000);
    sys.frostline_m = Some(sun.frostline_m);
    sys.record_verified_shade(ghost_world::AtlasShade {
        point: shade,
        occluder_ball_id: "rock-shade".into(),
        occluder_type_name: "Asteroid".into(),
        external_k: 2.7,
        verified_ms: 1_700_000_000_000,
        notes: "test shade".into(),
    });
    let atlas_path = dir.join("atlas.json");
    atlas.save(&atlas_path).unwrap();
    config.atlas_path = Some(atlas_path);
    inner.sunlight = Some(sun);
    let signals = Arc::clone(&inner.signals);

    let log_sink = crate::telemetry::LogSink::spawn(&log_path, "test").unwrap();
    let mut client = crate::telemetry::LoggingClient::new(
        StalledTravelClient {
            inner,
            stalled_dest: far_dest,
            stalled_flight: false,
            slow_capacitor: None,
        },
        Some(log_sink.clone()),
    );

    let responder = Arc::new(RecordingCheckInResponder::new(Ok(Some(
        crate::script_ipc::CheckInReply::CarryOn,
    ))));
    let reports_ref = Arc::clone(&responder.reports);
    let (stop_tx, stop_rx) = oneshot::channel::<()>();

    let daemon = async {
        let mut options = RunOptions::by(LocalOverlay::default());
        options.log = Some(log_sink.clone());
        options.atlas = Some(atlas);
        options.check_in = Some(responder);
        let stack = StackWatch::new(config.stack_file.clone());
        let mut session = Session::begin(
            &mut client,
            Some(&config),
            stack,
            &options,
            0,
            signals,
            LeaseHeartbeat::new(),
        )
        .await;
        tokio::select! {
            _ = session.run() => {}
            _ = stop_rx => {}
        }
        session.state.save().unwrap();
        session.state
    };

    let client_side = async {
        let fly = ScriptRequest::Fly {
            script_id: "remote:npub1coord:delegated-travel".into(),
            claim_seq: None,
            order_id: "remote:npub1coord:delegated-travel#1".into(),
            steps: crate::step::parse_mission_str(&format!(
                r#"[{{"do": "flight", "to": "point", "point": [{}, {}, {}], "leap": false}}]"#,
                far_dest[0], far_dest[1], far_dest[2]
            ))
            .unwrap(),
            requires: Default::default(),
            when_attacked: None,
            max_death_chance: None, raider_outlook_s: None, loot_kills: None, max_gear_loss_chance: None,
            avoid_zones: Vec::new(),
            override_escape: false,
        shield_on_failure: false,
            fuel_reserve_kg: None,
            return_casts: None,
            max_shell_injuries: None,
            on_stranger: None,
            on_escape: None,
            check_in_every_s: Some(15.0),
            stuck_after_check_ins: Some(3),
            switch_wait_s: None,
        max_online_leaps: None,
            allow_rights: routine_rights(),
            mode: ClaimMode::Normal,
        };
        let resp = ipc
            .round_trip("ci-beside-fly", fly, Duration::from_secs(10))
            .await
            .unwrap();
        assert!(matches!(resp, ScriptResponse::Accepted { .. }), "{resp:?}");

        // Send a Progress update while the delegated Travel step is executing inside beside.
        tokio::time::sleep(Duration::from_secs(5)).await;
        let prog = ScriptRequest::Progress {
            script_id: "remote:npub1coord:delegated-travel".into(),
            claim_seq: None,
            counts: std::collections::BTreeMap::from([("notes".to_owned(), 1.0)]),
        };
        let presp = ipc
            .round_trip("ci-beside-prog", prog, Duration::from_secs(5))
            .await
            .unwrap();
        assert!(matches!(presp, ScriptResponse::ProgressOk { .. }), "{presp:?}");

        let deadline = Instant::now() + Duration::from_secs(120);
        let mut poll_seq = 0u64;
        let outcome = loop {
            poll_seq += 1;
            let poll = ScriptRequest::Poll {
                script_id: "remote:npub1coord:delegated-travel".into(),
                claim_seq: None,
                order_id: "remote:npub1coord:delegated-travel#1".into(),
            };
            match ipc
                .round_trip(&format!("ci-beside-poll-{poll_seq}"), poll, Duration::from_secs(5))
                .await
                .unwrap()
            {
                ScriptResponse::Outcome { outcome, .. } => break outcome,
                ScriptResponse::Pending { .. } => {
                    if Instant::now() >= deadline {
                        let log_text = std::fs::read_to_string(&log_path).unwrap_or_default();
                        let reps = reports_ref.lock().unwrap().clone();
                        panic!(
                            "timed out waiting for delegated travel stuck outcome; reports={reps:?}\nlog={log_text}"
                        );
                    }
                    tokio::time::sleep(Duration::from_secs(3)).await;
                }
                other => panic!("unexpected poll response: {other:?}"),
            }
        };
        // Allow virtual time for shade recovery flight after stuck cancellation.
        tokio::time::sleep(Duration::from_secs(90)).await;
        let _ = stop_tx.send(());
        outcome
    };

    let (_state, outcome) = tokio::join!(daemon, client_side);
    assert!(!outcome.done, "{outcome:?}");
    assert_eq!(outcome.reason, "stuck", "{outcome:?}");
    assert!(outcome.text.contains("3 check-ins"), "{outcome:?}");

    let sent_reports = reports_ref.lock().unwrap().clone();
    assert_eq!(
        sent_reports.len(),
        2,
        "expected 2 non-stuck check-ins (flat=1 at 15s, flat=2 at 30s) inside beside before stuck at 45s: {sent_reports:?}"
    );
    assert!(
        sent_reports.iter().all(|r| {
            r.remaining_unit.as_deref() == Some("m_left")
                && r.remaining.unwrap_or(0.0) > 190_000.0
                && r.check_in_every_s == 15.0
                && r.stuck_after_check_ins == 3
        }),
        "{sent_reports:?}"
    );

    log_sink.flush();
    let raw = std::fs::read_to_string(&log_path).unwrap();
    let final_pos = client.inner().inner.position;
    assert!(
        client
            .inner()
            .inner
            .sunlight
            .as_ref()
            .is_some_and(|s| s.shaded(final_pos))
            || norm(sub(final_pos, shade)) < 800.0,
        "ship must move into shade after delegated travel stuck abort: pos={final_pos:?}\nlog={raw}"
    );
    let failed_msgs: Vec<Value> = raw
        .lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .filter(|r| r["kind"] == "decision" && r["name"] == "goal_failed")
        .collect();
    assert_eq!(failed_msgs.len(), 1, "must emit exactly one goal_failed: {failed_msgs:?}");
    assert_eq!(failed_msgs[0]["payload"]["reason"], json!("stuck"));
    assert_eq!(failed_msgs[0]["payload"]["stuck"], json!(true));
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn killed_script_after_failed_order_emits_goal_failed_on_lapse_takeover_and_daemon_restart() {
    let here = [100_000.0, 0.0, 0.0];
    let target = [100_000.0, 2_000.0, 0.0];
    let overlay = LocalOverlay::default();

    let failing_fly = |sid: &str, oid: &str| ScriptRequest::Fly {
        script_id: sid.to_owned(),
        claim_seq: None,
        order_id: oid.to_owned(),
        steps: parse_mission_str(r#"[{"do": "flight", "to": "point", "point": [500000000.0, 0.0, 0.0]}]"#)
            .unwrap(),
        requires: Default::default(),
        when_attacked: None,
        max_death_chance: None, raider_outlook_s: None, loot_kills: None, max_gear_loss_chance: None,
        avoid_zones: vec![],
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
        allow_rights: routine_rights(),
        mode: ClaimMode::Normal,
    };

    let read_goal_failed = |path: &std::path::Path| -> Vec<Value> {
        std::fs::read_to_string(path)
            .unwrap_or_default()
            .lines()
            .filter_map(|l| serde_json::from_str::<Value>(l).ok())
            .filter(|r| r["kind"] == "decision" && r["name"] == "goal_failed")
            .collect()
    };

    // Case A: Script's order fails, script dies before calling stuck()/Release/fly() ->
    // daemon emits exactly 1 goal_failed once its claim lapses past CLAIM_LAPSE_MS.
    {
        let (dir, config) = in_folder("killed_script_lapse");
        let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
        let log_path = dir.join("ship.ndjson");
        let mut game = LeapGame::new(here, target, 40.0);
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let log_sink = crate::telemetry::LogSink::spawn(&log_path, "test").unwrap();
        let daemon_log = log_sink.clone();
        let daemon = async {
            let mut options = RunOptions::by(overlay.clone());
            options.log = Some(daemon_log);
            let signals = Arc::clone(&game.signals);
            let stack = StackWatch::new(config.stack_file.clone());
            let mut session = Session::begin(
                &mut game,
                Some(&config),
                stack,
                &options,
                0,
                signals,
                LeaseHeartbeat::new(),
            )
            .await;
            tokio::select! {
                _ = session.run() => {}
                _ = stop_rx => {}
            }
            session.state.save().unwrap();
            session.state
        };
        let script_side = async {
            let resp = ipc
                .round_trip("a-fly", failing_fly("scr-dead-lapse", "ord-dead-lapse"), Duration::from_secs(10))
                .await
                .unwrap();
            assert!(matches!(resp, ScriptResponse::Accepted { .. }), "{resp:?}");
            // Wait until the order records its terminal Failed outcome (script then dies silently).
            let mut poll_i = 0u64;
            loop {
                poll_i += 1;
                let poll = ScriptRequest::Poll {
                    script_id: "scr-dead-lapse".into(),
                    claim_seq: None,
                    order_id: "ord-dead-lapse".into(),
                };
                if let ScriptResponse::Outcome { outcome, .. } = ipc
                    .round_trip(&format!("a-poll-{poll_i}"), poll, Duration::from_secs(5))
                    .await
                    .unwrap()
                {
                    assert!(!outcome.done);
                    break;
                }
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
            // Script dies without calling stuck() or Release. Before CLAIM_LAPSE_MS, still deferred.
            tokio::time::sleep(Duration::from_secs(5)).await;
            log_sink.flush();
            assert_eq!(
                read_goal_failed(&log_path).len(),
                0,
                "goal_failed must stay deferred while claim is still live"
            );
            // Advance past CLAIM_LAPSE_MS -> daemon flushes exactly 1 goal_failed.
            tokio::time::sleep(Duration::from_millis(CLAIM_LAPSE_MS + 10_000)).await;
            let _ = stop_tx.send(());
        };
        let (state, ()) = tokio::join!(daemon, script_side);
        log_sink.flush();
        let failed = read_goal_failed(&log_path);
        assert_eq!(failed.len(), 1, "expected 1 goal_failed on claim lapse: {failed:?}");
        assert_eq!(failed[0]["payload"]["reason"], json!("way_blocked"));
        assert!(state.pending_script_failures.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    // Case B: Script A's order fails and A dies; Script B takes the ship with --replace before
    // lapse -> daemon immediately flushes exactly 1 goal_failed for A.
    {
        let (dir, config) = in_folder("killed_script_takeover");
        let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
        let log_path = dir.join("ship.ndjson");
        let mut game = LeapGame::new(here, target, 40.0);
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let log_sink = crate::telemetry::LogSink::spawn(&log_path, "test").unwrap();
        let daemon_log = log_sink.clone();
        let daemon = async {
            let mut options = RunOptions::by(overlay.clone());
            options.log = Some(daemon_log);
            let signals = Arc::clone(&game.signals);
            let stack = StackWatch::new(config.stack_file.clone());
            let mut session = Session::begin(
                &mut game,
                Some(&config),
                stack,
                &options,
                0,
                signals,
                LeaseHeartbeat::new(),
            )
            .await;
            tokio::select! {
                _ = session.run() => {}
                _ = stop_rx => {}
            }
            session.state.save().unwrap();
            session.state
        };
        let script_side = async {
            let resp = ipc
                .round_trip("b-fly-a", failing_fly("scr-dead-a", "ord-dead-a"), Duration::from_secs(10))
                .await
                .unwrap();
            assert!(matches!(resp, ScriptResponse::Accepted { .. }), "{resp:?}");
            let mut poll_i = 0u64;
            loop {
                poll_i += 1;
                let poll = ScriptRequest::Poll {
                    script_id: "scr-dead-a".into(),
                    claim_seq: None,
                    order_id: "ord-dead-a".into(),
                };
                if let ScriptResponse::Outcome { outcome, .. } = ipc
                    .round_trip(&format!("b-poll-{poll_i}"), poll, Duration::from_secs(5))
                    .await
                    .unwrap()
                {
                    assert!(!outcome.done);
                    break;
                }
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
            // Script B takes over via --replace well before CLAIM_LAPSE_MS.
            let takeover = ScriptRequest::Fly {
                script_id: "scr-takeover-b".into(),
                claim_seq: None,
                order_id: "ord-b-1".into(),
                steps: parse_mission_str(
                    r#"[{"do": "flight", "to": "point", "point": [100000.0, 2000.0, 0.0]}]"#,
                )
                .unwrap(),
                requires: Default::default(),
                when_attacked: None,
                max_death_chance: None, raider_outlook_s: None, loot_kills: None, max_gear_loss_chance: None,
                avoid_zones: vec![],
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
                allow_rights: routine_rights(),
                mode: ClaimMode::Replace,
            };
            let b_resp = ipc
                .round_trip("b-fly-b", takeover, Duration::from_secs(10))
                .await
                .unwrap();
            assert!(matches!(b_resp, ScriptResponse::Accepted { .. }), "{b_resp:?}");
            tokio::time::sleep(Duration::from_secs(3)).await;
            let _ = stop_tx.send(());
        };
        let (state, ()) = tokio::join!(daemon, script_side);
        log_sink.flush();
        let failed = read_goal_failed(&log_path);
        assert_eq!(failed.len(), 1, "expected 1 goal_failed on takeover by another script: {failed:?}");
        assert_eq!(failed[0]["payload"]["reason"], json!("way_blocked"));
        assert!(state.pending_script_failures.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    // Case C: Script's order fails, script dies, AND the daemon restarts in between ->
    // persisted pending_script_failures survives restart and emits 1 goal_failed on lapse.
    {
        let (dir, config) = in_folder("killed_script_daemon_restart");
        let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
        let log_path = dir.join("ship.ndjson");
        let mut game = LeapGame::new(here, target, 40.0);

        // First daemon run: script order fails, daemon shuts down before claim lapses.
        let (stop_tx1, stop_rx1) = oneshot::channel::<()>();
        let log_sink1 = crate::telemetry::LogSink::spawn(&log_path, "test").unwrap();
        let daemon_log1 = log_sink1.clone();
        let daemon1 = async {
            let mut options = RunOptions::by(overlay.clone());
            options.log = Some(daemon_log1);
            let signals = Arc::clone(&game.signals);
            let stack = StackWatch::new(config.stack_file.clone());
            let mut session = Session::begin(
                &mut game,
                Some(&config),
                stack,
                &options,
                0,
                signals,
                LeaseHeartbeat::new(),
            )
            .await;
            tokio::select! {
                _ = session.run() => {}
                _ = stop_rx1 => {}
            }
            session.state.save().unwrap();
            session.state
        };
        let script1 = async {
            let resp = ipc
                .round_trip("c-fly", failing_fly("scr-dead-restart", "ord-dead-restart"), Duration::from_secs(10))
                .await
                .unwrap();
            assert!(matches!(resp, ScriptResponse::Accepted { .. }), "{resp:?}");
            let mut poll_i = 0u64;
            loop {
                poll_i += 1;
                let poll = ScriptRequest::Poll {
                    script_id: "scr-dead-restart".into(),
                    claim_seq: None,
                    order_id: "ord-dead-restart".into(),
                };
                if let ScriptResponse::Outcome { outcome, .. } = ipc
                    .round_trip(&format!("c-poll-{poll_i}"), poll, Duration::from_secs(5))
                    .await
                    .unwrap()
                {
                    assert!(!outcome.done);
                    break;
                }
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
            let _ = stop_tx1.send(());
        };
        let (state1, ()) = tokio::join!(daemon1, script1);
        log_sink1.flush();
        assert!(
            state1.pending_script_failures.contains_key("scr-dead-restart"),
            "pending failure must persist across daemon shutdown"
        );
        assert_eq!(read_goal_failed(&log_path).len(), 0);

        // Advance past CLAIM_LAPSE_MS while daemon is down, then restart a fresh Session.
        tokio::time::sleep(Duration::from_millis(CLAIM_LAPSE_MS + 10_000)).await;
        let (stop_tx2, stop_rx2) = oneshot::channel::<()>();
        let log_sink2 = crate::telemetry::LogSink::spawn(&log_path, "test").unwrap();
        let daemon_log2 = log_sink2.clone();
        let daemon2 = async {
            let mut options = RunOptions::by(overlay.clone());
            options.log = Some(daemon_log2);
            let signals = Arc::clone(&game.signals);
            let stack = StackWatch::new(config.stack_file.clone());
            let mut session = Session::begin(
                &mut game,
                Some(&config),
                stack,
                &options,
                0,
                signals,
                LeaseHeartbeat::new(),
            )
            .await;
            tokio::select! {
                _ = session.run() => {}
                _ = stop_rx2 => {}
            }
            session.state.save().unwrap();
            session.state
        };
        let wait2 = async {
            tokio::time::sleep(Duration::from_secs(3)).await;
            let _ = stop_tx2.send(());
        };
        let (state2, ()) = tokio::join!(daemon2, wait2);
        log_sink2.flush();
        let failed = read_goal_failed(&log_path);
        assert_eq!(
            failed.len(),
            1,
            "restarted daemon must emit exactly 1 goal_failed once claim lapses: {failed:?}"
        );
        assert_eq!(failed[0]["payload"]["reason"], json!("way_blocked"));
        assert!(state2.pending_script_failures.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[tokio::test(start_paused = true)]
async fn pending_script_failure_survives_rejected_or_duplicate_fly() {
    use crate::script_ipc::CLAIM_LAPSE_MS;

    let here = [100_000.0, 0.0, 0.0];
    let fly = |sid: &str, oid: &str, mode: ClaimMode| ScriptRequest::Fly {
        script_id: sid.to_owned(),
        claim_seq: None,
        order_id: oid.to_owned(),
        steps: parse_mission_str(r#"[{"do": "flight", "to": "point", "point": [100000.0, 2000.0, 0.0]}]"#)
            .unwrap(),
        requires: Default::default(),
        when_attacked: None,
        max_death_chance: None, raider_outlook_s: None, loot_kills: None, max_gear_loss_chance: None,
        avoid_zones: vec![],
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
        allow_rights: routine_rights(),
        mode,
    };
    let count_goal_failed = |p: &std::path::Path| -> usize {
        std::fs::read_to_string(p)
            .unwrap_or_default()
            .lines()
            .filter_map(|l| serde_json::from_str::<Value>(l).ok())
            .filter(|r| r["kind"] == "decision" && r["name"] == "goal_failed")
            .count()
    };

    // (1) Owner takes the ship after the failure and the script's next Fly arrives before flush:
    //     Fly is refused/evicted without wiping the pending failure, and 1 goal_failed is emitted.
    // (2) Another script replaces it (--replace) and both Flys lie in the same tick:
    //     old script's Fly is evicted without wiping the pending failure, and 1 goal_failed is emitted.
    // (3) Same order_id is resent (answered with stored Outcome) and the script then dies:
    //     pending failure stays held until claim lapses, then emits 1 goal_failed.
    // (4) Normal recovery: valid new Fly is accepted -> pending failure cleared, 0 goal_failed.
    for case in ["owner_takeover_then_fly", "same_tick_replace_and_fly", "duplicate_order_then_lapse", "normal_recovery_fly"] {
        let (dir, config) = in_folder(&format!("pending_fail_{case}"));
        let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
        let log_path = dir.join("ship.ndjson");
        let sink = crate::telemetry::LogSink::spawn(&log_path, "test").unwrap();
        let mut game = LeapGame::new(here, [100_000.0, 2_000.0, 0.0], 40.0);
        let mut options = RunOptions::by(LocalOverlay::default());
        options.log = Some(sink.clone());
        let signals = Arc::clone(&game.signals);
        let stack = StackWatch::new(config.stack_file.clone());
        let mut s = Session::begin(
            &mut game,
            Some(&config),
            stack,
            &options,
            0,
            signals,
            LeaseHeartbeat::new(),
        )
        .await;
        for _ in 0..2 {
            let _ = s.step_once().await;
        }
        s.state.claim_epoch = 1;
        s.state.script_claim = Some(crate::script_ipc::ScriptClaim {
            script_id: "A".into(),
            claim_seq: 1,
            last_seen_ms: now_ms(),
            has_active_order: false,
        });
        s.state
            .order_outcomes
            .insert("o1".into(), OrderOutcome::failed("o1", "the way is blocked", 0));
        s.state.pending_script_failures.insert(
            "A".into(),
            crate::arbiter::PendingScriptFailure {
                goal_id: "o1".into(),
                reason: "way_blocked".into(),
                error: "the way is blocked".into(),
                payload: json!({"goal_id": "o1", "reason": "way_blocked"}),
                claim_epoch: 1,
                recorded_ms: now_ms(),
            },
        );

        match case {
            "owner_takeover_then_fly" => {
                s.state.set_owner_held("flown_by_hand");
                let ask = ipc.round_trip("r1", fly("A", "o2", ClaimMode::Normal), Duration::from_secs(20));
                let mut ask = std::pin::pin!(ask);
                let _ = tokio::time::timeout(Duration::from_millis(1), ask.as_mut()).await;
                for _ in 0..3 {
                    let _ = s.step_once().await;
                }
                let resp = ask.await.unwrap();
                assert!(matches!(resp, ScriptResponse::Evicted { .. }), "{resp:?}");
                sink.flush();
                assert_eq!(count_goal_failed(&log_path), 1, "{case}");
                assert!(s.state.pending_script_failures.is_empty(), "{case}");
            }
            "same_tick_replace_and_fly" => {
                let ask_b = ipc.round_trip("r1", fly("B", "b1", ClaimMode::Replace), Duration::from_secs(20));
                let ask_a = ipc.round_trip("r2", fly("A", "o2", ClaimMode::Normal), Duration::from_secs(20));
                let mut ask_b = std::pin::pin!(ask_b);
                let mut ask_a = std::pin::pin!(ask_a);
                let _ = tokio::time::timeout(Duration::from_millis(1), ask_b.as_mut()).await;
                let _ = tokio::time::timeout(Duration::from_millis(1), ask_a.as_mut()).await;
                for _ in 0..3 {
                    let _ = s.step_once().await;
                }
                let resp_b = ask_b.await.unwrap();
                let resp_a = ask_a.await.unwrap();
                assert!(matches!(resp_b, ScriptResponse::Accepted { .. }), "{resp_b:?}");
                assert!(matches!(resp_a, ScriptResponse::Evicted { .. }), "{resp_a:?}");
                sink.flush();
                assert_eq!(count_goal_failed(&log_path), 1, "{case}");
                assert!(s.state.pending_script_failures.is_empty(), "{case}");
            }
            "duplicate_order_then_lapse" => {
                let ask = ipc.round_trip("r1", fly("A", "o1", ClaimMode::Normal), Duration::from_secs(20));
                let mut ask = std::pin::pin!(ask);
                let _ = tokio::time::timeout(Duration::from_millis(1), ask.as_mut()).await;
                for _ in 0..2 {
                    let _ = s.step_once().await;
                }
                let resp = ask.await.unwrap();
                assert!(matches!(resp, ScriptResponse::Outcome { .. }), "{resp:?}");
                assert!(
                    s.state.pending_script_failures.contains_key("A"),
                    "duplicate order_id must keep pending failure held until script acts or lapses"
                );
                sink.flush();
                assert_eq!(count_goal_failed(&log_path), 0, "{case}: before lapse");
                tokio::time::advance(Duration::from_millis(CLAIM_LAPSE_MS + 5_000)).await;
                for _ in 0..2 {
                    let _ = s.step_once().await;
                }
                sink.flush();
                assert_eq!(count_goal_failed(&log_path), 1, "{case}: after lapse");
                assert!(s.state.pending_script_failures.is_empty(), "{case}");
            }
            "normal_recovery_fly" => {
                let ask = ipc.round_trip("r1", fly("A", "o2", ClaimMode::Normal), Duration::from_secs(20));
                let mut ask = std::pin::pin!(ask);
                let _ = tokio::time::timeout(Duration::from_millis(1), ask.as_mut()).await;
                for _ in 0..2 {
                    let _ = s.step_once().await;
                }
                let resp = ask.await.unwrap();
                assert!(matches!(resp, ScriptResponse::Accepted { .. }), "{resp:?}");
                sink.flush();
                assert_eq!(count_goal_failed(&log_path), 0, "{case}");
                assert!(s.state.pending_script_failures.is_empty(), "{case}");
            }
            _ => unreachable!(),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// Without it, whoever gives orders sends the steps that came before `flight`, and gets no answer.
#[tokio::test(start_paused = true)]
async fn the_log_says_at_its_start_that_the_ship_takes_a_flight() {
    let (mut game, _) = game_at_rest();
    let dir = temp_dir("takes_a_flight");
    Box::pin(watch_session(&mut game, &dir, 2, None)).await.unwrap();
    let log = std::fs::read_to_string(dir.join("watch.ndjson")).unwrap();
    let mut records = log.lines().map(|line| serde_json::from_str::<Value>(line).unwrap());
    let start = records.find(|record| record["name"] == "start").unwrap();
    assert_eq!(start["payload"]["flight_step"], true);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn coordinator_switch_pauses_between_steps_in_shade_and_resumes_remaining_steps() {
    // End-to-end proof for cq #131:
    // 1. 2-step mission starts step 0 (wait 5 s) while sunlit (420 K, below overheat_at 500 K).
    // 2. Coordinator sends SwitchOrder with to_job="job-x" -> receives Switching { order_id, until_ms }.
    //    Repeating SwitchOrder returns the exact same until_ms without extending the limit.
    // 3. Step 0 finishes -> gmind does NOT start step 1, flies the sunlit ship physically into
    //    atlas shade first, and ONLY ONCE parked & shaded emits 1 mission_paused (0 goal_failed)
    //    and OrderOutcome { state: Failed, done: false, reason: "paused", step: 1,
    //    detail: { to_job: "job-x", stopped_at: "between_steps", safe_action: "seek_shade" } }.
    // 4. Higher-priority job X runs immediately and finishes as Done.
    // 5. Coordinator sends the remaining slice [step 1..] as a new order -> completes cleanly as Done.
    // 6. Unknown / finished SwitchOrder answers identically to CancelOrder.
    let (dir, mut config) = in_folder("switch_between_steps_resume");
    let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
    let log_path = dir.join("ship.ndjson");
    let here = [100_000.0, 0.0, 0.0];
    let shade = [100_000.0, 2_000.0, 0.0];
    let mut game = LeapGame::new(here, shade, 40.0);
    game.sun_k = 420.0;
    let mut sun = gmind_testgame::Sunlight::of(420.0, here, 320.0);
    sun.shades = vec![(shade, 700.0)];
    let mut atlas = ghost_world::Atlas::default();
    let sys = atlas.system_mut(game.system_id());
    sys.record_stars(&[[0.0; 3]], 1_000);
    sys.frostline_m = Some(sun.frostline_m);
    sys.record_verified_shade(ghost_world::AtlasShade {
        point: shade,
        occluder_ball_id: "rock-shade".into(),
        occluder_type_name: "Asteroid".into(),
        external_k: 2.7,
        verified_ms: 1_700_000_000_000,
        notes: "test shade".into(),
    });
    let atlas_path = dir.join("atlas.json");
    atlas.save(&atlas_path).unwrap();
    config.atlas_path = Some(atlas_path);
    game.sunlight = Some(sun);
    let signals = Arc::clone(&game.signals);

    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let log_sink = crate::telemetry::LogSink::spawn(&log_path, "test").unwrap();
    let daemon_log = log_sink.clone();
    let daemon = async {
        let mut options = RunOptions::by(LocalOverlay::default());
        options.log = Some(daemon_log);
        options.atlas = Some(atlas);
        let stack = StackWatch::new(config.stack_file.clone());
        let mut session = Session::begin(
            &mut game,
            Some(&config),
            stack,
            &options,
            0,
            signals,
            LeaseHeartbeat::new(),
        )
        .await;
        tokio::select! {
            _ = session.run() => {}
            _ = stop_rx => {}
        }
        session.state.save().unwrap();
        session.state
    };

    let all_steps = parse_mission_str(
        r#"[
            {"do": "flight", "to": "point", "point": [100000.0, 400.0, 0.0]},
            {"do": "flight", "to": "point", "point": [100000.0, 2000.0, 0.0]}
        ]"#,
    )
    .unwrap();
    let sid = "remote:npub1coord:job-a";
    let oid = "remote:npub1coord:job-a#1";

    let client_side = async {
        // Unknown order SwitchOrder answers order_unknown just like CancelOrder.
        let unk = ipc
            .round_trip(
                "sw-unk",
                ScriptRequest::SwitchOrder {
                    script_id: sid.into(),
                    claim_seq: None,
                    order_id: "never-seen".into(),
                    to_job: Some("job-x".into()),
                    reason: None,
                },
                Duration::from_secs(5),
            )
            .await
            .unwrap();
        let ScriptResponse::Outcome { outcome: unk_out, .. } = unk else {
            panic!("expected Outcome for unknown SwitchOrder, got {unk:?}");
        };
        assert_eq!(unk_out.reason, "order_unknown");

        // Launch 2-step mission.
        let fly = ScriptRequest::Fly {
            script_id: sid.into(),
            claim_seq: None,
            order_id: oid.into(),
            steps: all_steps.clone(),
            requires: Default::default(),
            when_attacked: None,
            max_death_chance: None, raider_outlook_s: None, loot_kills: None, max_gear_loss_chance: None,
            avoid_zones: vec![],
            override_escape: false,
            shield_on_failure: false,
            fuel_reserve_kg: None,
            return_casts: None,
            max_shell_injuries: None,
            on_stranger: None,
            on_escape: None,
            check_in_every_s: None,
            stuck_after_check_ins: None,
            switch_wait_s: Some(300.0),
            max_online_leaps: None,
            allow_rights: routine_rights(),
            mode: ClaimMode::Normal,
        };
        let acc = ipc.round_trip("sw-fly-a", fly, Duration::from_secs(5)).await.unwrap();
        let ScriptResponse::Accepted { claim_seq: Some(seq), .. } = acc else {
            panic!("expected Accepted, got {acc:?}");
        };

        // Wait 2 s so step 0 (400 m sunlit travel at 40 m/s = ~10 s virtual time) is actively
        // running inside MachineWork::beside, then send SwitchOrder twice.
        tokio::time::sleep(Duration::from_secs(2)).await;
        let sw1 = ipc
            .round_trip(
                "sw-req-1",
                ScriptRequest::SwitchOrder {
                    script_id: sid.into(),
                    claim_seq: Some(seq),
                    order_id: oid.into(),
                    to_job: Some("job-x".into()),
                    reason: Some("higher priority".into()),
                },
                Duration::from_secs(5),
            )
            .await
            .unwrap();
        let ScriptResponse::Switching { order_id: sw_oid, until_ms: until1, .. } = sw1 else {
            panic!("expected Switching, got {sw1:?}");
        };
        assert_eq!(sw_oid, oid);

        tokio::time::sleep(Duration::from_secs(1)).await;
        let sw2 = ipc
            .round_trip(
                "sw-req-2",
                ScriptRequest::SwitchOrder {
                    script_id: sid.into(),
                    claim_seq: Some(seq),
                    order_id: oid.into(),
                    to_job: Some("job-x".into()),
                    reason: Some("higher priority".into()),
                },
                Duration::from_secs(5),
            )
            .await
            .unwrap();
        let ScriptResponse::Switching { until_ms: until2, .. } = sw2 else {
            panic!("expected idempotent Switching, got {sw2:?}");
        };
        assert_eq!(until1, until2, "repeating SwitchOrder must not extend until_ms");

        // Poll until paused outcome arrives (after step 0 finishes AND ship flies into shade).
        let deadline = Instant::now() + Duration::from_secs(180);
        let mut polls = 0u64;
        let paused = loop {
            polls += 1;
            match ipc
                .round_trip(
                    &format!("sw-poll-{polls}"),
                    ScriptRequest::Poll {
                        script_id: sid.into(),
                        claim_seq: Some(seq),
                        order_id: oid.into(),
                    },
                    Duration::from_secs(5),
                )
                .await
                .unwrap()
            {
                ScriptResponse::Outcome { outcome, .. } => break outcome,
                ScriptResponse::Pending { .. } => {
                    assert!(Instant::now() < deadline, "timed out waiting for paused outcome");
                    tokio::time::sleep(Duration::from_secs(2)).await;
                }
                other => panic!("unexpected poll response: {other:?}"),
            }
        };

        // Repeating SwitchOrder after order ended returns the terminal Outcome like CancelOrder.
        let sw_after = ipc
            .round_trip(
                "sw-after",
                ScriptRequest::SwitchOrder {
                    script_id: sid.into(),
                    claim_seq: Some(seq),
                    order_id: oid.into(),
                    to_job: Some("job-x".into()),
                    reason: None,
                },
                Duration::from_secs(5),
            )
            .await
            .unwrap();
        assert!(
            matches!(sw_after, ScriptResponse::Outcome { ref outcome, .. } if outcome.reason == "paused"),
            "SwitchOrder on ended order must return stored Outcome: {sw_after:?}"
        );

        // Run higher-priority job X right away (shade step finishes immediately in virtual time).
        let fly_x = ScriptRequest::Fly {
            script_id: sid.into(),
            claim_seq: Some(seq),
            order_id: "remote:npub1coord:job-x#1".into(),
            steps: parse_mission_str(r#"[{"do": "flight", "to": "shade"}]"#).unwrap(),
            requires: Default::default(),
            when_attacked: None,
            max_death_chance: None, raider_outlook_s: None, loot_kills: None, max_gear_loss_chance: None,
            avoid_zones: vec![],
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
            allow_rights: routine_rights(),
            mode: ClaimMode::Normal,
        };
        let acc_x = ipc.round_trip("sw-fly-x", fly_x, Duration::from_secs(5)).await.unwrap();
        assert!(matches!(acc_x, ScriptResponse::Accepted { .. }), "{acc_x:?}");
        let mut x_polls = 0u64;
        let job_x_out = loop {
            x_polls += 1;
            tokio::time::sleep(Duration::from_secs(1)).await;
            match ipc
                .round_trip(
                    &format!("sw-poll-x-{x_polls}"),
                    ScriptRequest::Poll {
                        script_id: sid.into(),
                        claim_seq: Some(seq),
                        order_id: "remote:npub1coord:job-x#1".into(),
                    },
                    Duration::from_secs(5),
                )
                .await
                .unwrap()
            {
                ScriptResponse::Outcome { outcome, .. } => break outcome,
                ScriptResponse::Pending { .. } => {}
                other => panic!("unexpected job-x poll: {other:?}"),
            }
        };
        assert!(job_x_out.done, "job X must complete cleanly: {job_x_out:?}");

        // Resume remaining slice [paused.step..] as a fresh order (gmind keeps no resume state).
        let resume_slice = all_steps[paused.step as usize..].to_vec();
        assert_eq!(resume_slice.len(), 1);
        let fly_resume = ScriptRequest::Fly {
            script_id: sid.into(),
            claim_seq: Some(seq),
            order_id: "remote:npub1coord:job-a#2".into(),
            steps: resume_slice,
            requires: Default::default(),
            when_attacked: None,
            max_death_chance: None, raider_outlook_s: None, loot_kills: None, max_gear_loss_chance: None,
            avoid_zones: vec![],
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
            allow_rights: routine_rights(),
            mode: ClaimMode::Normal,
        };
        let acc_r = ipc.round_trip("sw-fly-resume", fly_resume, Duration::from_secs(5)).await.unwrap();
        assert!(matches!(acc_r, ScriptResponse::Accepted { .. }), "{acc_r:?}");
        let mut r_polls = 0u64;
        let resume_out = loop {
            r_polls += 1;
            tokio::time::sleep(Duration::from_secs(1)).await;
            match ipc
                .round_trip(
                    &format!("sw-poll-r-{r_polls}"),
                    ScriptRequest::Poll {
                        script_id: sid.into(),
                        claim_seq: Some(seq),
                        order_id: "remote:npub1coord:job-a#2".into(),
                    },
                    Duration::from_secs(5),
                )
                .await
                .unwrap()
            {
                ScriptResponse::Outcome { outcome, .. } => break outcome,
                ScriptResponse::Pending { .. } => {}
                other => panic!("unexpected resume poll: {other:?}"),
            }
        };
        let _ = stop_tx.send(());
        (paused, resume_out)
    };

    let (_state, (paused, resume_out)) = tokio::join!(daemon, client_side);
    assert_eq!(paused.state, crate::script_ipc::OrderState::Failed);
    assert!(!paused.done);
    assert_eq!(paused.reason, "paused", "{paused:?}");
    assert_eq!(paused.step, 1, "between-steps pause after step 0 must save step=1: {paused:?}");
    let detail = paused.detail.as_ref().expect("paused outcome must carry detail");
    assert_eq!(detail["to_job"], json!("job-x"));
    assert_eq!(detail["stopped_at"], json!("between_steps"));
    assert_eq!(detail["safe_action"], json!("seek_shade"));
    assert!(resume_out.done, "resumed slice must finish cleanly: {resume_out:?}");
    assert!(
        game.sunlight.as_ref().is_some_and(|s| s.shaded(game.position))
            || norm(sub(game.position, shade)) < 800.0,
        "ship must physically reach shade before emitting mission_paused: pos={:?}",
        game.position
    );

    log_sink.flush();
    let raw = std::fs::read_to_string(&log_path).unwrap();
    let paused_logs: Vec<Value> = raw
        .lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .filter(|r| r["kind"] == "decision" && r["name"] == "mission_paused")
        .collect();
    let failed_logs: Vec<Value> = raw
        .lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .filter(|r| r["kind"] == "decision" && r["name"] == "goal_failed")
        .collect();
    assert_eq!(paused_logs.len(), 1, "expected exactly 1 mission_paused: {paused_logs:?}");
    assert_eq!(failed_logs.len(), 0, "switch pause must emit no goal_failed: {failed_logs:?}");
    assert_eq!(paused_logs[0]["payload"]["reason"], json!("paused"));
    assert_eq!(paused_logs[0]["payload"]["step"], json!(1));
    assert_eq!(paused_logs[0]["payload"]["order_id"], json!(oid));
    assert_eq!(paused_logs[0]["payload"]["detail"]["to_job"], json!("job-x"));
    assert_eq!(paused_logs[0]["payload"]["detail"]["stopped_at"], json!("between_steps"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(start_paused = true)]
async fn coordinator_switch_via_checkin_safe_point_and_limit_and_never_mid_cast() {
    // Part 1: CheckInReply::Switch + script-marked safe_point() pauses at stopped_at="safe_point".
    // Also confirms Mission JSON parses switch_wait_s and rejects <= 0.
    let parsed_doc = crate::mission::parse_mission_doc_str(
        r#"{"format": 1, "switch_wait_s": 180.0, "steps": [{"do": "flight", "to": "shade"}]}"#,
    )
    .unwrap();
    assert_eq!(parsed_doc.switch_wait_s, Some(180.0));
    assert!(
        crate::mission::parse_mission_doc_str(
            r#"{"format": 1, "switch_wait_s": 0.0, "steps": [{"do": "flight", "to": "shade"}]}"#,
        )
        .is_err()
    );

    let (dir, config) = in_folder("switch_checkin_safe_point");
    let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
    let log_path = dir.join("ship.ndjson");
    let shade = [100_000.0, 2_000.0, 0.0];
    let mut game = LeapGame::new(shade, [shade[0], shade[1] + 500.0, 0.0], 40.0);
    let signals = Arc::clone(&game.signals);
    let responder = Arc::new(RecordingCheckInResponder::new(Ok(Some(
        crate::script_ipc::CheckInReply::Switch {
            to_job: Some("urgent-hauler".into()),
            reason: Some("needed at gate".into()),
        },
    ))));
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let log_sink = crate::telemetry::LogSink::spawn(&log_path, "test").unwrap();
    let daemon_log = log_sink.clone();
    let daemon = async {
        let mut options = RunOptions::by(LocalOverlay::default());
        options.log = Some(daemon_log);
        options.check_in = Some(responder);
        let stack = StackWatch::new(config.stack_file.clone());
        let mut session = Session::begin(
            &mut game,
            Some(&config),
            stack,
            &options,
            0,
            signals,
            LeaseHeartbeat::new(),
        )
        .await;
        tokio::select! {
            _ = session.run() => {}
            _ = stop_rx => {}
        }
    };
    let sid = "remote:npub1coord:sp-job";
    let oid = "remote:npub1coord:sp-job#1";
    let client_side = async {
        // Long wait step (600 s) with 10 s check-in cadence; CheckInReply::Switch fires at 10 s,
        // then script marks safe_point() before the 300 s limit and pauses at stopped_at="safe_point".
        let fly = ScriptRequest::Fly {
            script_id: sid.into(),
            claim_seq: None,
            order_id: oid.into(),
            steps: parse_mission_str(r#"[{"do": "wait", "seconds": 600, "reason": "long_wait", "until": "timer_elapsed"}]"#).unwrap(),
            requires: Default::default(),
            when_attacked: None,
            max_death_chance: None, raider_outlook_s: None, loot_kills: None, max_gear_loss_chance: None,
            avoid_zones: vec![],
            override_escape: false,
            shield_on_failure: false,
            fuel_reserve_kg: None,
            return_casts: None,
            max_shell_injuries: None,
            on_stranger: None,
            on_escape: None,
            check_in_every_s: Some(10.0),
            stuck_after_check_ins: Some(10),
            switch_wait_s: Some(300.0),
            max_online_leaps: None,
            allow_rights: routine_rights(),
            mode: ClaimMode::Normal,
        };
        let acc = ipc.round_trip("sp-fly", fly, Duration::from_secs(5)).await.unwrap();
        let ScriptResponse::Accepted { claim_seq: seq, .. } = acc else {
            panic!("expected Accepted, got {acc:?}");
        };
        // Before check-in fires, safe_point() reports switch_requested=false.
        tokio::time::sleep(Duration::from_secs(2)).await;
        let sp0 = ipc
            .round_trip(
                "sp-early",
                ScriptRequest::SafePoint {
                    script_id: sid.into(),
                    claim_seq: seq,
                    order_id: Some(oid.into()),
                },
                Duration::from_secs(5),
            )
            .await
            .unwrap();
        assert!(
            matches!(sp0, ScriptResponse::SafePointOk { switch_requested: false, .. }),
            "{sp0:?}"
        );

        // Wait past the 10 s check-in so CheckInReply::Switch arms pending_switch, then call safe_point().
        tokio::time::sleep(Duration::from_secs(15)).await;
        let sp1 = ipc
            .round_trip(
                "sp-trigger",
                ScriptRequest::SafePoint {
                    script_id: sid.into(),
                    claim_seq: seq,
                    order_id: Some(oid.into()),
                },
                Duration::from_secs(5),
            )
            .await
            .unwrap();
        assert!(
            matches!(
                sp1,
                ScriptResponse::SafePointOk { switch_requested: true, ref to_job, .. }
                    if to_job.as_deref() == Some("urgent-hauler")
            ),
            "{sp1:?}"
        );

        let deadline = Instant::now() + Duration::from_secs(30);
        let mut sp_polls = 0u64;
        let outcome = loop {
            sp_polls += 1;
            tokio::time::sleep(Duration::from_secs(1)).await;
            match ipc
                .round_trip(
                    &format!("sp-poll-{sp_polls}"),
                    ScriptRequest::Poll {
                        script_id: sid.into(),
                        claim_seq: seq,
                        order_id: oid.into(),
                    },
                    Duration::from_secs(5),
                )
                .await
                .unwrap()
            {
                ScriptResponse::Outcome { outcome, .. } => break outcome,
                ScriptResponse::Pending { .. } => {
                    assert!(Instant::now() < deadline, "timed out waiting for safe_point pause");
                }
                other => panic!("unexpected poll: {other:?}"),
            }
        };
        let _ = stop_tx.send(());
        outcome
    };
    let ((), sp_outcome) = tokio::join!(daemon, client_side);
    assert_eq!(sp_outcome.reason, "paused", "{sp_outcome:?}");
    assert_eq!(sp_outcome.step, 0);
    assert_eq!(sp_outcome.detail.as_ref().unwrap()["stopped_at"], json!("safe_point"));
    assert_eq!(sp_outcome.detail.as_ref().unwrap()["to_job"], json!("urgent-hauler"));
    let _ = std::fs::remove_dir_all(&dir);

    // Part 2a: default switch_wait_s (None -> 300 s) expires on a long step (slow recharge) that
    // never reaches a safe point, stops at stopped_at="limit", saves step=0, flies sunlit ship
    // to shade, and emits 1 mission_paused (0 goal_failed).
    // Part 2b: custom mission switch_wait_s (25 s) expires inside MachineWork::beside on a stalled
    // delegated travel step, breaks out at stopped_at="limit", flies sunlit ship to shade, and
    // emits 1 mission_paused (0 goal_failed).
    for (tag, custom_wait_s, step_json, mid_wait_s, to_job) in [
        (
            "default_300s",
            None,
            r#"[{"do": "recharge", "to": 240.0}]"#,
            150u64,
            "job-priority",
        ),
        (
            "custom_25s_beside",
            Some(25.0),
            r#"[{"do": "flight", "to": "point", "point": [100000.0, 200000.0, 0.0], "leap": false}]"#,
            10u64,
            "job-beside-limit",
        ),
    ] {
        let (dir2, mut config2) = in_folder(&format!("switch_limit_{tag}"));
        let ipc2 = ScriptIpcPaths::from_status_file(&config2.status_file);
        let log_path2 = dir2.join("ship.ndjson");
        let here2 = [100_000.0, 0.0, 0.0];
        let shade2 = [100_000.0, 2_000.0, 0.0];
        let mut inner2 = LeapGame::new(here2, shade2, 40.0);
        inner2.sun_k = 420.0;
        inner2.capacitor_mj = 100.0;
        inner2.fuel_kg = 500.0;
        let mut sun2 = gmind_testgame::Sunlight::of(420.0, here2, 320.0);
        sun2.shades = vec![(shade2, 700.0)];
        let mut atlas2 = ghost_world::Atlas::default();
        let sys2 = atlas2.system_mut(inner2.system_id());
        sys2.record_stars(&[[0.0; 3]], 1_000);
        sys2.frostline_m = Some(sun2.frostline_m);
        sys2.record_verified_shade(ghost_world::AtlasShade {
            point: shade2,
            occluder_ball_id: "rock-shade".into(),
            occluder_type_name: "Asteroid".into(),
            external_k: 2.7,
            verified_ms: 1_700_000_000_000,
            notes: "test shade".into(),
        });
        let atlas_path2 = dir2.join("atlas.json");
        atlas2.save(&atlas_path2).unwrap();
        config2.atlas_path = Some(atlas_path2);
        inner2.sunlight = Some(sun2);
        let signals2 = Arc::clone(&inner2.signals);
        let stalled_dest = [100_000.0, 200_000.0, 0.0];
        let mut game2 = StalledTravelClient {
            inner: inner2,
            stalled_dest,
            stalled_flight: false,
            slow_capacitor: custom_wait_s.is_none().then_some((100.0, Instant::now())),
        };
        let (stop_tx2, stop_rx2) = oneshot::channel::<()>();
        let log_sink2 = crate::telemetry::LogSink::spawn(&log_path2, "test").unwrap();
        let daemon_log2 = log_sink2.clone();
        let daemon2 = async {
            let mut options = RunOptions::by(LocalOverlay::default());
            options.log = Some(daemon_log2);
            options.atlas = Some(atlas2);
            if custom_wait_s.is_some() {
                // Keep stalled travel inside MachineWork::beside (~50 s across 8 legs) past the
                // 25 s custom switch_wait_s so MachineWork::beside itself triggers stopped_at="limit".
                options.poll_interval = Duration::from_secs(4);
            }
            let stack = StackWatch::new(config2.stack_file.clone());
            let mut session = Session::begin(
                &mut game2,
                Some(&config2),
                stack,
                &options,
                0,
                signals2,
                LeaseHeartbeat::new(),
            )
            .await;
            tokio::select! {
                _ = session.run() => {}
                _ = stop_rx2 => {}
            }
        };
        let sid2 = format!("remote:npub1coord:limit-{tag}");
        let oid2 = format!("remote:npub1coord:limit-{tag}#1");
        let client_side2 = async {
            let fly = ScriptRequest::Fly {
                script_id: sid2.clone(),
                claim_seq: None,
                order_id: oid2.clone(),
                steps: parse_mission_str(step_json).unwrap(),
                requires: Default::default(),
                when_attacked: None,
                max_death_chance: None, raider_outlook_s: None, loot_kills: None, max_gear_loss_chance: None,
                avoid_zones: vec![],
                override_escape: false,
                shield_on_failure: false,
                fuel_reserve_kg: None,
                return_casts: None,
                max_shell_injuries: None,
                on_stranger: None,
                on_escape: None,
                check_in_every_s: Some(600.0),
                stuck_after_check_ins: Some(10),
                switch_wait_s: custom_wait_s,
                max_online_leaps: None,
                allow_rights: routine_rights(),
                mode: ClaimMode::Normal,
            };
            let acc = ipc2.round_trip("lim-fly", fly, Duration::from_secs(5)).await.unwrap();
            let ScriptResponse::Accepted { claim_seq: seq, .. } = acc else {
                panic!("{tag}: expected Accepted, got {acc:?}");
            };
            tokio::time::sleep(Duration::from_secs(5)).await;
            let sw = ipc2
                .round_trip(
                    "lim-sw",
                    ScriptRequest::SwitchOrder {
                        script_id: sid2.clone(),
                        claim_seq: seq,
                        order_id: oid2.clone(),
                        to_job: Some(to_job.into()),
                        reason: Some("limit test".into()),
                    },
                    Duration::from_secs(5),
                )
                .await
                .unwrap();
            assert!(matches!(sw, ScriptResponse::Switching { .. }), "{tag}: {sw:?}");

            // Mid-way before the limit, order must still be Pending.
            tokio::time::sleep(Duration::from_secs(mid_wait_s)).await;
            let mid_poll = ipc2
                .round_trip(
                    "lim-poll-mid",
                    ScriptRequest::Poll {
                        script_id: sid2.clone(),
                        claim_seq: seq,
                        order_id: oid2.clone(),
                    },
                    Duration::from_secs(5),
                )
                .await
                .unwrap();
            assert!(
                matches!(mid_poll, ScriptResponse::Pending { .. }),
                "{tag}: must not pause before limit: {mid_poll:?}"
            );

            // Advance past the limit + shade transit time; order must pause at stopped_at="limit".
            let deadline = Instant::now() + Duration::from_secs(300);
            let mut idx = 0u64;
            let outcome = loop {
                idx += 1;
                tokio::time::sleep(Duration::from_secs(5)).await;
                match ipc2
                    .round_trip(
                        &format!("lim-poll-{idx}"),
                        ScriptRequest::Poll {
                            script_id: sid2.clone(),
                            claim_seq: seq,
                            order_id: oid2.clone(),
                        },
                        Duration::from_secs(5),
                    )
                    .await
                    .unwrap()
                {
                    ScriptResponse::Outcome { outcome, .. } => break outcome,
                    ScriptResponse::Pending { .. } => {
                        assert!(Instant::now() < deadline, "{tag}: timed out waiting for limit pause");
                    }
                    other => panic!("{tag}: unexpected poll: {other:?}"),
                }
            };
            let _ = stop_tx2.send(());
            outcome
        };
        let ((), lim_outcome) = tokio::join!(daemon2, client_side2);
        assert_eq!(lim_outcome.reason, "paused", "{tag}: {lim_outcome:?}");
        assert_eq!(lim_outcome.step, 0, "{tag}: mid-step limit stop must keep step=0: {lim_outcome:?}");
        assert_eq!(lim_outcome.detail.as_ref().unwrap()["stopped_at"], json!("limit"), "{tag}");
        assert_eq!(lim_outcome.detail.as_ref().unwrap()["to_job"], json!(to_job), "{tag}");
        assert!(
            game2.inner.sunlight.as_ref().is_some_and(|s| s.shaded(game2.inner.position))
                || norm(sub(game2.inner.position, shade2)) < 800.0,
            "{tag}: ship must physically reach shade before limit pause completes: pos={:?}",
            game2.inner.position
        );
        log_sink2.flush();
        let raw2 = std::fs::read_to_string(&log_path2).unwrap();
        let paused2: Vec<Value> = raw2
            .lines()
            .filter_map(|l| serde_json::from_str::<Value>(l).ok())
            .filter(|r| r["kind"] == "decision" && r["name"] == "mission_paused")
            .collect();
        let failed2: Vec<Value> = raw2
            .lines()
            .filter_map(|l| serde_json::from_str::<Value>(l).ok())
            .filter(|r| r["kind"] == "decision" && r["name"] == "goal_failed")
            .collect();
        assert_eq!(paused2.len(), 1, "{tag}: {paused2:?}");
        assert_eq!(failed2.len(), 0, "{tag}: {failed2:?}");
        let _ = std::fs::remove_dir_all(&dir2);
    }

    // Part 3: (a) Never pauses mid-cast even past switch_wait_s limit; (b) if the last step
    // finishes before pause, order ends as Done (not paused); (c) owner takeover during switch
    // wait wins with owner_stopped instead of paused.
    let (dir3, config3) = in_folder("switch_edge_guards");
    let log_path3 = dir3.join("ship.ndjson");
    let sink3 = crate::telemetry::LogSink::spawn(&log_path3, "test").unwrap();
    let mut game3 = LeapGame::new(shade, [shade[0], shade[1] + 500.0, 0.0], 40.0);
    let mut options3 = RunOptions::by(LocalOverlay::default());
    options3.log = Some(sink3.clone());
    let signals3 = Arc::clone(&game3.signals);
    let stack3 = StackWatch::new(config3.stack_file.clone());
    let mut s = Session::begin(
        &mut game3,
        Some(&config3),
        stack3,
        &options3,
        0,
        signals3,
        LeaseHeartbeat::new(),
    )
    .await;

    // 3a. Mid-cast guard: even after switch_wait_s expires, an active cast holds off pause.
    let cast_steps = parse_mission_str(
        r#"[{"do": "wait", "seconds": 60, "reason": "hold", "until": "timer_elapsed"}]"#,
    )
    .unwrap();
    let mut goal_cast =
        crate::arbiter::mission_to_active_goal("ord-cast", 2, "sha-cast", &cast_steps).unwrap();
    goal_cast.script_id = Some("remote:npub1coord:s3".into());
    goal_cast.order_id = Some("ord-cast".into());
    goal_cast.background = false;
    goal_cast.switch_wait_s = Some(1.0);
    s.state.goals.push(goal_cast);
    let now0 = s.check_in.clock_ms();
    assert!(s.state.request_switch_for_goal("ord-cast", Some("job-x".into()), None, now0).is_some());
    tokio::time::advance(Duration::from_secs(10)).await;
    // Mark an active non-orphan cast in progress so watch_switch_pause must wait past until_ms.
    s.check_orphan_cast = false;
    s.cast_plotted = true;
    let _ = s.step_once().await;
    assert!(
        s.state.goals.iter().any(|g| g.id == "ord-cast"),
        "cast_plotted must prevent pausing even past switch_wait_s limit"
    );
    assert!(!s.state.order_outcomes.contains_key("ord-cast"));

    // 3b. Owner takeover during switch wait wins with owner_stopped (not paused).
    s.state.claim_epoch = 1;
    s.state.script_claim = Some(crate::script_ipc::ScriptClaim {
        script_id: "remote:npub1coord:s3".into(),
        claim_seq: 1,
        last_seen_ms: now_ms(),
        has_active_order: true,
    });
    s.cast_plotted = false;
    s.state.set_owner_held("flown_by_hand");
    let _ = s.step_once().await;
    let owner_out = s.state.order_outcomes.get("ord-cast").expect("expected owner_stopped outcome");
    assert_eq!(owner_out.reason, "owner_stopped", "{owner_out:?}");

    // 3c. Last step already completed before switch pause fires -> goal retires as Done, not paused.
    s.state.clear_owner_held();
    let done_steps = parse_mission_str(r#"[{"do": "flight", "to": "shade"}]"#).unwrap();
    let mut goal_done =
        crate::arbiter::mission_to_active_goal("ord-done", 2, "sha-done", &done_steps).unwrap();
    goal_done.script_id = Some("remote:npub1coord:s4".into());
    goal_done.order_id = Some("ord-done".into());
    // Simulate last step already completed right before switch pause checks it.
    match &mut goal_done.goal {
        crate::arbiter::GoalKind::DelegatedStep { completed, .. } => {
            *completed = true;
        }
        crate::arbiter::GoalKind::Sequence { steps, .. } => {
            if let Some(crate::arbiter::GoalKind::DelegatedStep { completed, .. }) =
                steps.first_mut()
            {
                *completed = true;
            }
        }
        _ => {}
    }
    s.state.goals.push(goal_done);
    let now1 = s.check_in.clock_ms();
    let _ = s.state.request_switch_for_goal("ord-done", Some("job-y".into()), None, now1);
    let _ = s.step_once().await;
    let done_out = s.state.order_outcomes.get("ord-done").expect("expected Done outcome");
    assert!(done_out.done, "last step completing before pause must end as Done: {done_out:?}");
    assert_eq!(done_out.state, crate::script_ipc::OrderState::Done, "{done_out:?}");
    assert_ne!(done_out.reason, "paused", "{done_out:?}");

    sink3.flush();
    let raw3 = std::fs::read_to_string(&log_path3).unwrap();
    let paused3: Vec<Value> = raw3
        .lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .filter(|r| r["kind"] == "decision" && r["name"] == "mission_paused")
        .collect();
    assert_eq!(paused3.len(), 0, "neither mid-cast, owner takeover, nor finished last step may emit mission_paused: {paused3:?}");
    let _ = std::fs::remove_dir_all(&dir3);
}

#[tokio::test(start_paused = true)]
async fn coordinator_switch_skips_unsafe_sun_boundary_bounds_securing_against_wall_and_raises_shield() {
    // Regression tests from scripts' review of #131:
    // (a) 600 K sun (and 520 K), no known shade, no cast drive: boundary after step 0 is NOT a
    //     safe stopping point, so step 1 runs and flies the ship into shade with 0 injuries and
    //     completes cleanly as Done (never hanging 1,800 s retrying refused casts).
    // (a2) Same 600 K no-shade no-cast-drive ship when switch_wait_s limit expires (wait_s = 3 s):
    //      securing hits cast refusal / bounded timeout and ends promptly as paused with
    //      safe_action = "not_reached" and 0 injuries so the next job can take the ship out.
    // (b) 420 K cool sun (and 600 K hot sun with no cast drive), known shade blocked behind a wall
    //     with Leap refused: securing stalls against the wall, hits the bounded securing timeout,
    //     clears seek_shade, stops, and ends as paused with safe_action = "not_reached" and 0
    //     injuries instead of hanging 1,800 s.
    // (c) Mission that lowered its Displacement Shield and pauses parked in shade raises the
    //     shield (safe_action = "raise_shield", raise_shield queued) instead of leaving it down.
    async fn run_case(
        name: &str,
        sun_k: f64,
        known_shade: bool,
        wall: bool,
        no_cast_drive: bool,
        wait_s: f64,
        end_y: f64,
    ) -> (OrderOutcome, f64, bool, f64) {
        let (dir, mut config) = in_folder(&format!("switch_safe_{name}"));
        let ipc = ScriptIpcPaths::from_status_file(&config.status_file);
        let log_path = dir.join("ship.ndjson");
        let here = [1.5e10, 0.0, 0.0];
        let shade = [1.5e10, if wall { 2_700.0 } else { 3_000.0 }, 0.0];
        let mut game = LeapGame::new(here, shade, 40.0);
        game.sun_k = sun_k;
        let mut sun = gmind_testgame::Sunlight::of(sun_k, here, 320.0);
        sun.shades = vec![(shade, 700.0)];
        game.ship.internal_k = 320.0;
        let mut atlas = ghost_world::Atlas::default();
        let sys = atlas.system_mut(game.system_id());
        sys.record_stars(&[[0.0; 3]], 1_000);
        sys.frostline_m = Some(sun.frostline_m);
        if known_shade {
            sys.record_verified_shade(ghost_world::AtlasShade {
                point: shade,
                occluder_ball_id: "rock-shade".into(),
                occluder_type_name: "Asteroid".into(),
                external_k: 2.7,
                verified_ms: 1_700_000_000_000,
                notes: "test shade".into(),
            });
        }
        let atlas_path = dir.join("atlas.json");
        atlas.save(&atlas_path).unwrap();
        config.atlas_path = Some(atlas_path);
        game.sunlight = Some(sun);
        if wall {
            game.wall = |_, to| to[1] > 1_500.0;
            game.wanders = true;
            game.goes_around = true;
            game.refuses = &["activate_module"];
        }
        if no_cast_drive {
            game.no_cast_drive = true;
        }
        game.may_wait_s = f64::INFINITY;
        let signals = Arc::clone(&game.signals);
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let log_sink = crate::telemetry::LogSink::spawn(&log_path, "test").unwrap();
        let daemon_log = log_sink.clone();
        let steps = parse_mission_str(&format!(
            r#"[{{"do": "flight", "to": "point", "point": [15000000000.0, 600.0, 0.0]}}, {{"do": "flight", "to": "point", "point": [15000000000.0, {end_y}, 0.0]}}]"#
        ))
        .unwrap();
        let sid = format!("remote:npub1coord:{name}");
        let oid = format!("remote:npub1coord:{name}#1");
        let daemon = async {
            let mut options = RunOptions::by(LocalOverlay::default());
            options.log = Some(daemon_log);
            options.atlas = Some(atlas);
            let stack = StackWatch::new(config.stack_file.clone());
            let mut session = Session::begin(
                &mut game,
                Some(&config),
                stack,
                &options,
                0,
                signals,
                LeaseHeartbeat::new(),
            )
            .await;
            tokio::select! {
                _ = session.run() => {}
                _ = stop_rx => {}
            }
        };
        let client = async {
            let fly = ScriptRequest::Fly {
                script_id: sid.clone(),
                claim_seq: None,
                order_id: oid.clone(),
                steps,
                requires: Default::default(),
                when_attacked: None,
                max_death_chance: None, raider_outlook_s: None, loot_kills: None, max_gear_loss_chance: None,
                avoid_zones: vec![],
                override_escape: false,
                shield_on_failure: false,
                fuel_reserve_kg: None,
                return_casts: None,
                max_shell_injuries: None,
                on_stranger: None,
                on_escape: None,
                check_in_every_s: None,
                stuck_after_check_ins: None,
                switch_wait_s: Some(wait_s),
                max_online_leaps: None,
                allow_rights: routine_rights(),
                mode: ClaimMode::Normal,
            };
            let acc = ipc.round_trip("f", fly, Duration::from_secs(5)).await.unwrap();
            let ScriptResponse::Accepted { claim_seq: Some(seq), .. } = acc else {
                panic!("{name}: expected Accepted, got {acc:?}");
            };
            let start = Instant::now();
            tokio::time::sleep(Duration::from_secs(4)).await;
            let sw = ipc
                .round_trip(
                    "s",
                    ScriptRequest::SwitchOrder {
                        script_id: sid.clone(),
                        claim_seq: Some(seq),
                        order_id: oid.clone(),
                        to_job: Some("job-x".into()),
                        reason: None,
                    },
                    Duration::from_secs(5),
                )
                .await
                .unwrap();
            assert!(matches!(sw, ScriptResponse::Switching { .. }), "{name}: {sw:?}");
            let mut n = 0u64;
            let out = loop {
                n += 1;
                tokio::time::sleep(Duration::from_secs(5)).await;
                match ipc
                    .round_trip(
                        &format!("p{n}"),
                        ScriptRequest::Poll {
                            script_id: sid.clone(),
                            claim_seq: Some(seq),
                            order_id: oid.clone(),
                        },
                        Duration::from_secs(5),
                    )
                    .await
                    .unwrap()
                {
                    ScriptResponse::Outcome { outcome, .. } => break outcome,
                    ScriptResponse::Pending { .. } => {
                        assert!(
                            start.elapsed() < Duration::from_secs(300),
                            "{name}: hung > 300 s waiting for switch outcome"
                        );
                    }
                    other => panic!("{name}: unexpected poll {other:?}"),
                }
            };
            let elapsed_s = start.elapsed().as_secs_f64();
            let _ = stop_tx.send(());
            (out, elapsed_s)
        };
        let ((out, elapsed_s), ()) = tokio::join!(client, daemon);
        let sl = game.sunlight.as_ref().unwrap();
        let injuries = sl.injuries;
        let in_shade = sl.shaded(game.position);
        let _ = std::fs::remove_dir_all(&dir);
        (out, elapsed_s, in_shade, injuries)
    }

    // (a) 600 K and 520 K sun, no known shade, no cast drive -> skips unsafe between-steps
    //     boundary so step 1 flies out of the sun into shade with 0 injuries and finishes Done.
    for (tag, sun_k) in [("hot_dry_unknown", 600.0), ("warm_dry_unknown", 520.0)] {
        let (out, elapsed_s, in_shade, injuries) =
            run_case(tag, sun_k, false, false, true, 300.0, 3_000.0).await;
        assert!(out.done, "{tag}: must let step 1 escape sun and finish Done: {out:?}");
        assert!(in_shade, "{tag}: must reach shade");
        assert!(injuries < 1.0, "{tag}: expected 0 injuries, got {injuries}");
        assert!(elapsed_s < 120.0, "{tag}: finished too slowly ({elapsed_s:.1} s)");
    }

    // (a2) 600 K sun, no known shade, no cast drive, short limit (wait_s = 3 s) -> securing fails
    //      cast / hits bounded timeout and ends promptly as paused with safe_action="not_reached".
    {
        let (out, elapsed_s, _in_shade, injuries) =
            run_case("hot_dry_limit", 600.0, false, false, true, 3.0, 3_000.0).await;
        assert_eq!(out.reason, "paused", "{out:?}");
        assert_eq!(out.detail.as_ref().unwrap()["stopped_at"], json!("limit"));
        assert_eq!(out.detail.as_ref().unwrap()["safe_action"], json!("not_reached"));
        assert!(injuries < 1.0, "hot_dry_limit must break out before injuries: {injuries}");
        assert!(elapsed_s < 60.0, "hot_dry_limit took too long: {elapsed_s:.1} s");
    }

    // (b) 420 K cool sun and (c) 600 K hot sun (no cast drive), known shade blocked behind a wall,
    //     Leap refused -> securing detects wall stall and finishes promptly as paused with
    //     safe_action="not_reached" and 0 injuries (never hanging 1,800 s).
    for (tag, sun_k, dry) in [("cool_wall", 420.0, false), ("hot_dry_wall", 600.0, true)] {
        let (out, elapsed_s, _in_shade, injuries) =
            run_case(tag, sun_k, true, true, dry, 300.0, 900.0).await;
        assert_eq!(out.reason, "paused", "{tag}: {out:?}");
        assert_eq!(out.detail.as_ref().unwrap()["safe_action"], json!("not_reached"), "{tag}: {out:?}");
        assert!(injuries < 1.0, "{tag}: expected 0 injuries, got {injuries}");
        assert!(elapsed_s < 120.0, "{tag}: securing hung too long ({elapsed_s:.1} s)");
    }

    // (shield) Mission that lowered its Displacement Shield and pauses already parked in shade
    //          queues raise_shield and records safe_action="raise_shield".
    let (dir_sh, config_sh) = in_folder("switch_raise_shield");
    let shade = [100_000.0, 2_000.0, 0.0];
    let mut game_sh = LeapGame::new(shade, [shade[0], shade[1] + 500.0, 0.0], 40.0);
    game_sh.shield = Some(Shield::down());
    let options_sh = RunOptions::by(LocalOverlay::default());
    let signals_sh = Arc::clone(&game_sh.signals);
    let stack_sh = StackWatch::new(config_sh.stack_file.clone());
    let mut s = Session::begin(
        &mut game_sh,
        Some(&config_sh),
        stack_sh,
        &options_sh,
        0,
        signals_sh,
        LeaseHeartbeat::new(),
    )
    .await;
    let _ = s.step_once().await;
    let shield_steps = parse_mission_str(
        r#"[{"do": "shield", "up": false}, {"do": "flight", "to": "point", "point": [100000.0, 2500.0, 0.0]}]"#,
    )
    .unwrap();
    let mut goal_sh =
        crate::arbiter::mission_to_active_goal("ord-sh", 2, "sha-sh", &shield_steps).unwrap();
    goal_sh.script_id = Some("remote:npub1coord:sh".into());
    goal_sh.order_id = Some("ord-sh".into());
    goal_sh.shield_on_failure = true;
    // Step 0 (shield down) already completed; paused at boundary before step 1 in shade.
    if let crate::arbiter::GoalKind::Sequence { ref mut cursor, .. } = goal_sh.goal {
        *cursor = 1;
    }
    s.state.goals.push(goal_sh);
    let t0 = s.check_in.clock_ms();
    assert!(s.state.request_switch_for_goal("ord-sh", Some("job-x".into()), None, t0).is_some());
    let _ = s.step_once().await;
    let sh_out = s
        .state
        .order_outcomes
        .get("ord-sh")
        .expect("expected paused outcome")
        .clone();
    let queued_raise = s.state.raise_shield.is_some();
    drop(s);
    assert_eq!(sh_out.reason, "paused", "{sh_out:?}");
    assert_eq!(
        sh_out.detail.as_ref().unwrap()["safe_action"],
        json!("raise_shield"),
        "parked-in-shade pause after shield-down step must raise shield: {sh_out:?}"
    );
    assert!(
        queued_raise || game_sh.is_shielded(),
        "shield must be raised (or queued to raise) when pausing a mission that lowered it"
    );
    let _ = std::fs::remove_dir_all(&dir_sh);
}

#[tokio::test]
async fn cast_over_capacity_refusal_reports_payload_and_capacity_kg_in_outcome_and_goal_failed() {
    let dest = [500_000_000.0, 0.0, 0.0];
    let steps = parse_mission_str(
        r#"[{"do": "cast", "point": [500000000.0, 0.0, 0.0], "refuel": false}]"#,
    )
    .unwrap();
    let recorded_with_masses = json!({
        "arrival": 1.0,
        "capacity_kg": 13_576_000.0,
        "castable": false,
        "charge_s": 14.2,
        "cooldown_s": 0.0,
        "distance": 500_000_000.0,
        "fuel_held_kg": 500.0,
        "fuel_kg": 160.0,
        "fuel_short": false,
        "heat_k": 55.0,
        "heat_limit_k": 800.0,
        "landing_spread": 8.2,
        "limit": "capacity",
        "no_generator": false,
        "over_capacity": true,
        "payload_kg": 13_612_483.0,
        "reaches": {"charge": 4.1e16, "fathom": 4.1e16},
        "settle_left_s": 0.0,
        "temperature_k": 74.5,
        "walled": false,
        "why_not": "over capacity"
    });
    let recorded_without_masses = json!({
        "arrival": 1.0,
        "castable": false,
        "cooldown_s": 0.0,
        "distance": 500_000_000.0,
        "fuel_held_kg": 500.0,
        "fuel_kg": 160.0,
        "fuel_short": false,
        "heat_k": 55.0,
        "heat_limit_k": 800.0,
        "landing_spread": 8.2,
        "limit": "capacity",
        "no_generator": false,
        "over_capacity": true,
        "settle_left_s": 0.0,
        "walled": false
    });

    // Helper: runs one cast order through Session against a recorded get_cast_quote reply.
    // `finish_mode`: "release" (script releases claim), "stuck" (script calls stuck()), or "stack" (no script_id).
    async fn run_case(
        tag: &str,
        steps: &[MissionStep],
        dest: [f64; 3],
        quote: Value,
        finish_mode: &str,
    ) -> (Option<OrderOutcome>, Vec<Value>) {
        let (dir, config) = in_folder(tag);
        let log_path = dir.join("watch.ndjson");
        let sink = crate::telemetry::LogSink::spawn(&log_path, "test").unwrap();
        let mut game = LeapGame::new([0.0, 0.0, 0.0], dest, 40.0);
        game.cast_quote_override = Some(quote);
        let mut options = RunOptions::by(LocalOverlay::default());
        options.log = Some(sink.clone());
        let signals = Arc::clone(&game.signals);
        let stack = StackWatch::new(config.stack_file.clone());
        let mut session = Session::begin(
            &mut game,
            Some(&config),
            stack,
            &options,
            0,
            signals,
            LeaseHeartbeat::new(),
        )
        .await;
        let mut goal =
            crate::arbiter::mission_to_active_goal("ord-overcap", 2, "sha-overcap", steps)
                .unwrap();
        if finish_mode != "stack" {
            goal.script_id = Some("scr-overcap".into());
            goal.order_id = Some("ord-overcap".into());
        }
        session.state.goals.push(goal);
        for _ in 0..8 {
            let _ = session.step_once().await;
            if session.state.goals.is_empty() {
                break;
            }
        }
        assert!(
            session.state.goals.is_empty(),
            "{tag}: over_capacity cast must fail immediately"
        );
        let outcome = session.state.order_outcomes.get("ord-overcap").cloned();
        if finish_mode == "release" {
            let world = session.observe().await.unwrap().unwrap().world;
            let _ = session
                .handle_script_request(
                    ScriptRequest::Release {
                        script_id: "scr-overcap".into(),
                        claim_seq: None,
                    },
                    &world,
                )
                .await;
        } else if finish_mode == "stuck" {
            let world = session.observe().await.unwrap().unwrap().world;
            let _ = session
                .handle_script_request(
                    ScriptRequest::Stuck {
                        script_id: "scr-overcap".into(),
                        claim_seq: None,
                        reason: outcome
                            .as_ref()
                            .map(|o| o.text.clone())
                            .unwrap_or_else(|| "over capacity".into()),
                    },
                    &world,
                )
                .await;
        }
        drop(session);
        sink.flush();
        let log = decisions(&log_path);
        let failed = named(&log, "goal_failed");
        let _ = std::fs::remove_dir_all(&dir);
        (outcome, failed)
    }

    let expected_detail = json!({"payload_kg": 13_612_483.0, "capacity_kg": 13_576_000.0});

    // (1) Script order + release, with recorded payload_kg and capacity_kg.
    let (out_rel, failed_rel) =
        run_case("overcap_rel", &steps, dest, recorded_with_masses.clone(), "release").await;
    let out_rel = out_rel.expect("order outcome must be recorded");
    assert_eq!(out_rel.state, OrderState::Failed);
    assert_eq!(out_rel.reason, "way_blocked", "{out_rel:?}");
    assert!(out_rel.text.contains("over payload capacity"), "{out_rel:?}");
    assert!(out_rel.text.contains("13612483"), "{out_rel:?}");
    assert!(out_rel.text.contains("13576000"), "{out_rel:?}");
    assert_eq!(out_rel.detail, Some(expected_detail.clone()), "{out_rel:?}");
    assert_eq!(failed_rel.len(), 1, "{failed_rel:?}");
    assert_eq!(failed_rel[0]["reason"], json!("way_blocked"));
    assert_eq!(failed_rel[0]["detail"], expected_detail);
    let err_rel = failed_rel[0]["error"].as_str().unwrap_or_default();
    assert!(
        err_rel.contains("over payload capacity")
            && err_rel.contains("13612483")
            && err_rel.contains("13576000"),
        "{err_rel}"
    );

    // (2) Script order + stuck(), preserving detail on the merged goal_failed.
    let (out_stuck, failed_stuck) =
        run_case("overcap_stuck", &steps, dest, recorded_with_masses.clone(), "stuck").await;
    let out_stuck = out_stuck.expect("order outcome must be recorded");
    assert_eq!(out_stuck.reason, "way_blocked");
    assert_eq!(out_stuck.detail, Some(expected_detail.clone()));
    assert_eq!(failed_stuck.len(), 1, "{failed_stuck:?}");
    assert_eq!(failed_stuck[0]["reason"], json!("way_blocked"));
    assert_eq!(failed_stuck[0]["detail"], expected_detail);

    // (3) Non-script (stack) goal, logging goal_failed immediately with detail.
    let (_out_stack, failed_stack) =
        run_case("overcap_stack", &steps, dest, recorded_with_masses, "stack").await;
    assert_eq!(failed_stack.len(), 1, "{failed_stack:?}");
    assert_eq!(failed_stack[0]["reason"], json!("way_blocked"));
    assert_eq!(failed_stack[0]["detail"], expected_detail);

    // (4) Recorded over_capacity quote without payload_kg/capacity_kg: exact text of today, no detail.
    let (out_plain, failed_plain) =
        run_case("overcap_plain", &steps, dest, recorded_without_masses, "release").await;
    let out_plain = out_plain.expect("order outcome must be recorded");
    assert_eq!(out_plain.reason, "way_blocked", "{out_plain:?}");
    assert!(
        out_plain
            .text
            .contains("bubble over payload capacity (carry less or fit more Cast Torches)"),
        "{out_plain:?}"
    );
    assert_eq!(out_plain.detail, None, "{out_plain:?}");
    assert_eq!(failed_plain.len(), 1, "{failed_plain:?}");
    assert_eq!(failed_plain[0]["reason"], json!("way_blocked"));
    assert!(
        failed_plain[0].get("detail").is_none(),
        "quote without masses must omit detail: {:?}",
        failed_plain[0]
    );
    assert!(
        failed_plain[0]["error"]
            .as_str()
            .unwrap_or_default()
            .contains("bubble over payload capacity (carry less or fit more Cast Torches)"),
        "{:?}",
        failed_plain[0]
    );
}

#[tokio::test(start_paused = true)]
async fn preflight_refuses_mission_with_impossible_blind_arrival_cast_cap_shortfall_before_first_step() {
    use ghost_world::atlas::{Atlas, AtlasGate, AtlasLandmark};

    let build_atlas = |with_dest_star: bool| {
        let mut atlas = Atlas::default();
        {
            let home = atlas.system_mut(30_000_001);
            home.system_name = "HOME-SYS".to_owned();
            home.record_gate(AtlasGate {
                to_system_id: 30_000_002,
                to_system_name: "DEST-SYS".to_owned(),
                recorded_ms: 1,
            });
            home.record_landmark(AtlasLandmark {
                kind: "gate".to_owned(),
                name: "Stargate (DEST-SYS)".to_owned(),
                position: [1_000_000.0, 0.0, 0.0],
                to_system_id: Some(30_000_002),
                to_system_name: Some("DEST-SYS".to_owned()),
                radius_m: None,
                frostline_m: None,
                sun_frostline_m: None,
            });
        }
        {
            let dest = atlas.system_mut(30_000_002);
            dest.system_name = "DEST-SYS".to_owned();
            if with_dest_star {
                dest.stars.push([0.0, 0.0, 0.0]);
                // Frostline 160 Gm -> at 10 Gm from star, sunlit temp is 600 K (>= 450 K overheat).
                dest.frostline_m = Some(1.6e11);
            }
            dest.record_gate(AtlasGate {
                to_system_id: 30_000_001,
                to_system_name: "HOME-SYS".to_owned(),
                recorded_ms: 1,
            });
            // Return gate 16 Gm from target point [1.0e10, 0.0, 0.0].
            dest.record_landmark(AtlasLandmark {
                kind: "gate".to_owned(),
                name: "Stargate (HOME-SYS)".to_owned(),
                position: [2.6e10, 0.0, 0.0],
                to_system_id: Some(30_000_001),
                to_system_name: Some("HOME-SYS".to_owned()),
                radius_m: None,
                frostline_m: None,
                sun_frostline_m: None,
            });
        }
        atlas
    };

    let cast_steps = parse_mission_str(
        r#"[
            {"do": "shield", "up": false},
            {"do": "jump", "gate_to": "30000002"},
            {"do": "cast", "point": [10000000000.0, 0.0, 0.0], "system": "30000002"}
        ]"#,
    )
    .unwrap();
    let hot_flight_50km_steps = parse_mission_str(
        r#"[
            {"do": "shield", "up": false},
            {"do": "flight", "to": "point", "point": [10000050000.0, 0.0, 0.0]}
        ]"#,
    )
    .unwrap();
    let hot_cast_16gm_steps = parse_mission_str(
        r#"[
            {"do": "shield", "up": false},
            {"do": "cast", "point": [10000000000.0, 0.0, 0.0], "refuel": false}
        ]"#,
    )
    .unwrap();

    for (
        tag,
        steps,
        start_sys,
        start_pos,
        expected_step_idx,
        expected_label,
        cap_max_mj,
        leap_mps,
        spread_per_gm_m,
        with_dest_star,
        quote_arrival,
        quote_miss_chance,
        expect_refused,
    ) in [
        (
            "small_cap_497_mj_cast_refused_while_walled",
            &cast_steps,
            30_000_001u64,
            None,
            2usize,
            "step 3 (cast)",
            497.0,
            1_000.0,
            None,
            true,
            None,
            None,
            true,
        ),
        (
            "eris_497_mj_1000mps_proportional_spread_refused",
            &hot_cast_16gm_steps,
            30_000_002u64,
            Some([26_000_000_000.0, 0.0, 0.0]),
            1usize,
            "step 2 (cast)",
            497.0,
            1_000.0,
            Some(30_437.5),
            true,
            None,
            None,
            true,
        ),
        (
            "splittable_497_mj_2078mps_proportional_spread_accepted",
            &hot_cast_16gm_steps,
            30_000_002u64,
            Some([26_000_000_000.0, 0.0, 0.0]),
            1usize,
            "step 2 (cast)",
            497.0,
            2_078.0,
            Some(30_437.5),
            true,
            None,
            None,
            false,
        ),
        (
            "unsplit_180_mj_2078mps_proportional_spread_refused",
            &hot_cast_16gm_steps,
            30_000_002u64,
            Some([26_000_000_000.0, 0.0, 0.0]),
            1usize,
            "step 2 (cast)",
            180.0,
            2_078.0,
            Some(30_437.5),
            true,
            None,
            None,
            true,
        ),
        (
            "hot_50km_flight_to_point_at_497_mj_accepted",
            &hot_flight_50km_steps,
            30_000_002u64,
            Some([10_000_000_000.0, 0.0, 0.0]),
            1usize,
            "step 2 (flight)",
            497.0,
            1_000.0,
            None,
            true,
            None,
            None,
            false,
        ),
        (
            "large_cap_accepted",
            &cast_steps,
            30_000_001u64,
            None,
            2usize,
            "step 3 (cast)",
            2_500.0,
            1_000.0,
            None,
            true,
            None,
            None,
            false,
        ),
        (
            "unknown_dest_star_accepted",
            &cast_steps,
            30_000_001u64,
            None,
            2usize,
            "step 3 (cast)",
            497.0,
            1_000.0,
            None,
            false,
            None,
            None,
            false,
        ),
        (
            "miss_risk_split_candidate_accepted",
            &cast_steps,
            30_000_001u64,
            None,
            2usize,
            "step 3 (cast)",
            497.0,
            1_000.0,
            None,
            true,
            Some(0.98),
            Some(0.12),
            false,
        ),
    ] {
        let (mut game, _) = game_at_rest();
        game.set_leap_speed(leap_mps);
        game.fit_cast_gear();
        game.shield = Some(Shield::up());
        // Simulate real Ghost Protocol walled/shielded quote (`castable: false` with valid spread/reaches).
        game.quote_castable = Some(false);
        game.quote_arrival = quote_arrival;
        game.quote_miss_chance = quote_miss_chance;
        game.ship.solar_system_id = start_sys;
        if let Some(pos) = start_pos {
            game.position = pos;
        }
        game.capacitor_capacity_mj = cap_max_mj;
        game.capacitor_mj = cap_max_mj;
        game.leap_drain_mw = 2.0;
        game.spread_per_gm_m = spread_per_gm_m;
        game.landing_spread_m = if spread_per_gm_m.is_some() {
            None
        } else {
            Some(487_000.0)
        };

        let (dir, mut config) = in_folder(&format!("cast_cap_preflight_{tag}"));
        let ipc = ScriptIpcPaths::from_daemon_dir(&dir);
        let atlas_path = dir.join("atlas.json");
        build_atlas(with_dest_star).save(&atlas_path).unwrap();
        config.atlas_path = Some(atlas_path);
        let mut s = begin(&mut game, &config, &LocalOverlay::default()).await;
        let _ = s.step_once().await;

        let req = ScriptRequest::Fly {
            script_id: "coord".to_owned(),
            claim_seq: None,
            order_id: format!("ord-{tag}"),
            steps: steps.clone(),
            requires: Default::default(),
            when_attacked: None,
            max_death_chance: None, raider_outlook_s: None, loot_kills: None, max_gear_loss_chance: None,
            avoid_zones: Vec::new(),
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
            allow_rights: routine_rights(),
            mode: ClaimMode::Normal,
        };
        let ask = ipc.round_trip("req-1", req, Duration::from_secs(20));
        let mut ask = std::pin::pin!(ask);
        let _ = tokio::time::timeout(Duration::from_millis(1), ask.as_mut()).await;
        for _ in 0..2 {
            let _ = s.step_once().await;
        }
        let resp = ask.await.unwrap();
        if expect_refused {
            let ScriptResponse::Outcome { outcome, .. } = resp else {
                panic!("{tag}: expected immediate Outcome::Refused, got {resp:?}");
            };
            assert_eq!(outcome.state, OrderState::Refused, "{tag}: {outcome:?}");
            assert_eq!(outcome.reason, "low_capacitor", "{tag}: {outcome:?}");
            assert_eq!(
                outcome.step, expected_step_idx as i64,
                "{tag}: expected 0-based step {expected_step_idx}: {outcome:?}"
            );
            assert!(
                outcome.text.contains(expected_label)
                    && outcome.text.contains("blind-arrival cast cap shortfall")
                    && outcome.text.contains("needs ")
                    && outcome.text.contains(&format!("{cap_max_mj:.1} MJ")),
                "{tag}: refusal must name step, MJ needed, and MJ held: {}",
                outcome.text
            );
            assert!(s.state.goals.is_empty(), "{tag}: refused mission must not enter goals");
            drop(s);
            assert_eq!(
                game.calls.get("deactivate_module").copied().unwrap_or(0),
                0,
                "{tag}: step 0 (shield down) must not run"
            );
            assert_eq!(
                game.calls.get("jump").copied().unwrap_or(0),
                0,
                "{tag}: step 1 (jump) must not run"
            );
            assert_eq!(
                game.calls.get("cast_plot").copied().unwrap_or(0),
                0,
                "{tag}: step 2 (cast) must not run"
            );
        } else {
            assert!(
                matches!(resp, ScriptResponse::Accepted { .. }),
                "{tag}: expected Accepted, got {resp:?}"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
