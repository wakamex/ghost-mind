//! Sanitized real-Stillness wire-contract and live-incident replay tests.
//!
//! Every mock reply in this module matches the real Ghost Protocol JSON layout observed on live
//! servers (with 100% synthetic IDs, positions, and names):
//! - `list_abilities` uses `{"modules": [...], "ship_powered": ...}` (no top-level `"abilities"`),
//! - `get_cast_status` nests `plot.aligned` / `plot.off_rad` with `plot: null` when unplotted (no
//!   top-level `"plotted"` or `"aligned"` keys),
//! - `list_modules` carries online `Leap`, `Leap Booster`, `Torchlighter`, `Cast Torch`, and
//!   `Cutting Laser` entries,
//! - `list_ships` includes own-character parked hulls (`pilot_id == self_character_id`) and
//!   unpiloted hulls (`pilot_id: null`),
//! - `MockClient` enforces the authoritative 44-command Ghost Protocol argument schema.

use crate::arbiter::run_arbiter_daemon_session;
use crate::daemon::{DaemonConfig, EventSignals, LeaseHeartbeat};
use crate::step::parse_mission_str;
use crate::overlay::LocalOverlay;
use crate::runner::{RunOptions, run_mission};
use crate::safety::SafetyLimits;
use gmind_client::MockClient;
use serde_json::json;
use std::sync::Arc;
use std::time::Duration;

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "gmind_wire_contract_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn real_stillness_modules(cast_gear_online: bool) -> serde_json::Value {
    json!({
        "modules": [
            {"module_id": 1000000000101u64, "type_name": "Fuel Bay", "online": true, "slot_online": true},
            {"module_id": 1000000000102u64, "type_name": "Leap", "online": true, "slot_online": true},
            {"module_id": 1000000000103u64, "type_name": "Leap Booster", "online": true, "slot_online": true},
            {"module_id": 1000000000104u64, "type_name": "Leap Booster", "online": true, "slot_online": true},
            {"module_id": 1000000000105u64, "type_name": "Torchlighter", "online": cast_gear_online, "slot_online": cast_gear_online},
            {"module_id": 1000000000106u64, "type_name": "Cast Torch", "online": cast_gear_online, "slot_online": cast_gear_online},
            {"module_id": 1000000000107u64, "type_name": "Cutting Laser", "online": true, "slot_online": true}
        ]
    })
}

fn real_stillness_abilities() -> serde_json::Value {
    json!({
        "ship_powered": true,
        "modules": [
            {
                "module_id": 1000000000101u64,
                "name": "Fuel Bay",
                "online": true,
                "abilities": [{"ability": "offline", "usable": true}]
            },
            {
                "module_id": 1000000000102u64,
                "name": "Leap",
                "online": true,
                "abilities": [{"ability": "activate", "usable": true}]
            }
        ]
    })
}

fn seed_real_stillness_combat_env(client: &mut MockClient, cast_gear_online: bool) {
    client.set_default("get_character_sheet", json!({"character_id": 1000001}));
    client.set_default(
        "get_ship_state",
        json!({
            "ball_id": "9000000000000000001",
            "berthed": false,
            "in_space": true,
            "max_speed": 77.7,
            "mode_name": "manual",
            "position": [10_000.0, 0.0, 0.0],
            "radius": 28.3,
            "ship_item_id": 1000000000099u64,
            "ship_name": "Test Hull",
            "solar_system_id": 30000001,
            "speed": 10.0,
            "velocity": [0.0, 0.0, -10.0]
        }),
    );
    client.set_default(
        "get_temperature",
        json!({"external": 2.7, "internal": 371.1, "overheat_at": 500.0, "state": "normal"}),
    );
    client.set_default(
        "get_shell_status",
        json!({"shell_points": 22.0, "shell_points_cap": 100.0}),
    );
    client.set_default(
        "get_vitals",
        json!({
            "capacitor": 257.15,
            "capacitor_capacity": 257.16,
            "cargo_capacity": 362.1,
            "cargo_used": 165.2,
            "fuel": 1473.6,
            "fuel_capacity": 1498.4,
            "hull_damage": 418.3,
            "hull_hp": 1681.7
        }),
    );
    // 4 attacking NPC drones + own parked hull + unpiloted empty hull.
    client.set_default(
        "list_ships",
        json!({
            "count": 6,
            "ships": [
                {"ball_id": "9000000000000000011", "name": "Frail Mycena", "npc": true, "distance": 795.0, "speed": 60.0, "attacking_me": true, "targeting_me": true},
                {"ball_id": "9000000000000000012", "name": "Frail Mycena", "npc": true, "distance": 819.0, "speed": 60.0, "attacking_me": true, "targeting_me": true},
                {"ball_id": "9000000000000000013", "name": "Frail Mycena", "npc": true, "distance": 1508.0, "speed": 60.0, "attacking_me": true, "targeting_me": true},
                {"ball_id": "9000000000000000014", "name": "Frail Mycena", "npc": true, "distance": 2075.0, "speed": 60.0, "attacking_me": true, "targeting_me": true},
                {"ball_id": "9000000000000000020", "name": "Own Parked Hull", "npc": false, "owner_id": 1000001, "pilot_id": 1000001, "pilot_name": "Self Pilot", "distance": 2400.0, "speed": 0.0, "attacking_me": false, "targeting_me": false},
                {"ball_id": "9000000000000000021", "name": "Empty Hull", "npc": false, "owner_id": 1000002, "pilot_id": null, "distance": 300.0, "speed": 0.0, "attacking_me": false, "targeting_me": false}
            ]
        }),
    );
    client.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
    client.set_default("get_flight_input", json!({"guided": {"flight": null}}));
    client.set_default("list_abilities", real_stillness_abilities());
    client.set_default("list_modules", real_stillness_modules(cast_gear_online));
    client.set_default("get_beam_state", json!({"firing": false, "range": 2500.0}));
    client.set_default("list_cargo", json!({"items": [{"item_id": 1000000000201u64, "type_name": "Thermal Salve", "quantity": 12.0}]}));
    client.set_default("list_landmarks", json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}));
    client.set_default(
        "list_nearby",
        json!({"objects": [{"ball_id": "9000000000000000030", "type_name": "Grist", "category_name": "Asteroid", "distance": 250_000.0}]}),
    );
    client.set_default("list_overview", json!({"objects": []}));
    client.set_default("get_direction", json!({"direction": [1.0, 0.0, 0.0], "distance": 250_000.0, "centre_distance": 250_200.0}));
    client.set_default("get_collision_shapes", json!({"shapes": []}));
    client.set_default("use_item", json!({"ok": true}));
    client.set_default("fly_to", json!({"issued": true}));
    client.set_default("activate_module", json!({"ok": true}));
    client.set_default("stop", json!({"ok": true}));
    client.set_default(
        "get_cast_quote",
        json!({"arrival": 1.0, "castable": true, "cooldown_s": 0.0, "landing_spread": 10.0, "fuel_short": false}),
    );
    client.set_default("cast_plot", json!({"aligning": true}));
    client.set_default("cast_commit", json!({"pending": true}));
}

#[tokio::test]
async fn live_wire_replay_frail_mycena_arbiter_casts_away_with_real_stillness_payloads() {
    let dir = temp_dir("frail_cast");
    let mut client = MockClient::new();
    seed_real_stillness_combat_env(&mut client, true);
    // Tick 1 observation: no cast plotted; then EscapeCast aligns and lands with real nested plot.
    client.push_reply(
        "get_cast_status",
        json!({"arrival": null, "charging": false, "phase": null, "plot": null}),
    );
    client.push_reply(
        "get_cast_status",
        json!({"arrival": null, "charging": false, "phase": null, "plot": {"aligned": false, "off_rad": 0.9}}),
    );
    client.push_reply(
        "get_cast_status",
        json!({"arrival": null, "charging": false, "phase": null, "plot": {"aligned": true, "off_rad": 5.7e-6}}),
    );
    client.push_reply(
        "get_cast_status",
        json!({"arrival": null, "charging": true, "phase": {"name": "charge", "left_s": 12.0}, "plot": {"aligned": true}}),
    );
    client.set_default(
        "get_cast_status",
        json!({"arrival": {"outcome": "arrived", "off_m": 8.0}, "charging": false, "phase": null, "plot": null}),
    );

    let mut cfg = DaemonConfig::with_defaults(dir.join("stack.toml")).unwrap();
    cfg.control_file = dir.join("control.json");
    cfg.status_file = dir.join("status.json");
    cfg.tick_interval = Duration::ZERO;
    cfg.max_ticks = 1;
    let opts = RunOptions {
        poll_interval: Duration::ZERO,
        limits: SafetyLimits {
            self_character_id: Some(1000001),
            ..SafetyLimits::default()
        },
        ..RunOptions::default()
    };

    let rep = run_arbiter_daemon_session(
        &mut client,
        &cfg,
        &LocalOverlay::default(),
        &opts,
        0,
        EventSignals::new(),
        LeaseHeartbeat::new(),
    )
    .await
    .unwrap();
    assert_eq!(rep.guard_escapes, 1);
    assert!(
        client.history().iter().any(|c| c.command == "cast_commit"),
        "arbiter must EscapeCast immediately on 4-Frail-Mycena attack with real Stillness list_modules"
    );
    assert!(
        !client.history().iter().any(|c| c.command == "fly_to"),
        "arbiter must not sublight fly_to when EscapeCast succeeds"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn live_wire_replay_frail_mycena_without_cast_gear_activates_real_leap_module() {
    let dir = temp_dir("frail_leap");
    let mut client = MockClient::new();
    seed_real_stillness_combat_env(&mut client, false);
    client.set_default(
        "get_cast_status",
        json!({"arrival": null, "charging": false, "phase": null, "plot": null}),
    );

    let mut cfg = DaemonConfig::with_defaults(dir.join("stack.toml")).unwrap();
    cfg.control_file = dir.join("control.json");
    cfg.status_file = dir.join("status.json");
    cfg.tick_interval = Duration::ZERO;
    cfg.max_ticks = 1;
    let opts = RunOptions {
        poll_interval: Duration::ZERO,
        limits: SafetyLimits {
            self_character_id: Some(1000001),
            ..SafetyLimits::default()
        },
        ..RunOptions::default()
    };

    let rep = run_arbiter_daemon_session(
        &mut client,
        &cfg,
        &LocalOverlay::default(),
        &opts,
        0,
        EventSignals::new(),
        LeaseHeartbeat::new(),
    )
    .await
    .unwrap();
    assert_eq!(rep.guard_escapes, 1);
    let act = client
        .history()
        .iter()
        .find(|c| c.command == "activate_module")
        .expect("without cast gear, arbiter must activate the online Leap module from list_modules");
    assert_eq!(act.arguments["module_id"], json!(1000000000102u64));
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn live_wire_replay_mission1_refuel_cast_harvest_and_cooldown_return_cast() {
    let mut client = MockClient::new();
    client.set_default(
        "get_ship_state",
        json!({
            "ball_id": "9000000000000000001",
            "in_space": true,
            "position": [10_000.0, 0.0, 0.0],
            "speed": 0.0,
            "solar_system_id": 30000001
        }),
    );
    client.set_default(
        "get_temperature",
        json!({"external": 2.7, "internal": 75.0, "overheat_at": 500.0}),
    );
    client.set_default(
        "get_shell_status",
        json!({"shell_points": 2.0, "shell_points_cap": 100.0}),
    );
    client.set_default(
        "get_vitals",
        json!({"hull_hp": 2100.0, "hull_damage": 0.0, "capacitor": 257.0, "capacitor_capacity": 257.2, "fuel": 1468.0, "fuel_capacity": 1498.4}),
    );
    client.set_default("list_ships", json!({"ships": []}));
    client.set_default("get_dock_status", json!({"docked": false, "docking_mode": false}));
    client.set_default("get_flight_input", json!({"guided": {"flight": null}}));
    client.set_default("list_abilities", real_stillness_abilities());
    client.set_default("list_modules", real_stillness_modules(true));
    client.set_default("list_charges", json!({"loaded": {"type_name": "Lens"}, "available": []}));
    client.set_default("list_landmarks", json!({"landmarks": [{"kind": "Sun", "position": [0.0, 0.0, 0.0]}]}));
    client.set_default("list_overview", json!({"objects": []}));
    client.set_default("get_direction", json!({"direction": [1.0, 0.0, 0.0], "distance": 1_200.0, "centre_distance": 1_300.0}));
    client.set_default("get_collision_shapes", json!({"shapes": []}));

    // Step 0 pre-cast refuel: first load pending: true, second hits CustomNotify (bays now full).
    client.push_reply(
        "refuel",
        json!({"issued": true, "item_id": 1000000000301u64, "loads": 1, "pending": true, "requested": 30}),
    );
    client.push_error(
        "refuel",
        gmind_client::GameError::new(-32000, "game_error", "The game refused it (CustomNotify)"),
    );

    // Cast quotes: step 0 ready immediately; step 2 hits post-cast cooldown_s first then ready.
    client.push_reply(
        "get_cast_quote",
        json!({"arrival": 1.0, "castable": true, "cooldown_s": 0.0, "landing_spread": 8.2, "external_k": 2.7}),
    );
    client.push_reply(
        "get_cast_quote",
        json!({"arrival": 1.0, "castable": false, "cooldown_s": 18.0, "landing_spread": 8.2, "external_k": 2.7}),
    );
    client.set_default(
        "get_cast_quote",
        json!({"arrival": 1.0, "castable": true, "cooldown_s": 0.0, "landing_spread": 8.2, "external_k": 2.7}),
    );
    client.set_default("cast_plot", json!({"aligning": true}));
    client.set_default("cast_commit", json!({"pending": true}));

    // Step 0 cast status sequence (nested plot.aligned + charge + early clear + arrival).
    client.push_reply("get_cast_status", json!({"arrival": null, "charging": false, "phase": null, "plot": {"aligned": false, "off_rad": 1.1}}));
    client.push_reply("get_cast_status", json!({"arrival": null, "charging": false, "phase": null, "plot": {"aligned": true, "off_rad": 5.0e-6}}));
    client.push_reply("get_cast_status", json!({"arrival": null, "charging": true, "phase": {"name": "charge", "left_s": 10.0}, "plot": {"aligned": true}}));
    client.push_reply("get_cast_status", json!({"arrival": null, "charging": false, "phase": null, "plot": null}));
    client.push_reply("get_cast_status", json!({"arrival": {"outcome": "arrived"}, "charging": false, "phase": null, "plot": null}));
    // Step 2 return cast status sequence.
    client.push_reply("get_cast_status", json!({"arrival": null, "charging": false, "phase": null, "plot": {"aligned": true, "off_rad": 1.0e-5}}));
    client.push_reply("get_cast_status", json!({"arrival": null, "charging": true, "phase": {"name": "charge", "left_s": 10.0}, "plot": {"aligned": true}}));
    client.set_default("get_cast_status", json!({"arrival": {"outcome": "arrived"}, "charging": false, "phase": null, "plot": null}));

    // Step 1 harvest: empty post-cast grid once -> rock appears -> start_mining cooldown -> ore piece -> tractor pull completes.
    client.push_reply("list_nearby", json!({"objects": []}));
    client.push_reply(
        "list_nearby",
        json!({"objects": [{"ball_id": "9000000000000000040", "type_name": "Grist", "group_name": "Asteroid", "distance": 1_200.0}]}),
    );
    client.push_reply(
        "list_nearby",
        json!({"objects": [{"ball_id": "9000000000000000041", "type_name": "Grist Ore", "group_name": "Ore", "distance": 800.0}]}),
    );
    client.push_reply(
        "list_nearby",
        json!({"objects": [{"ball_id": "9000000000000000041", "type_name": "Grist Ore", "group_name": "Ore", "distance": 250.0}]}),
    );
    client.set_default("list_nearby", json!({"objects": []}));

    client.push_error(
        "start_mining",
        gmind_client::GameError::new(-32000, "game_error", "No fitted module can mine right now: module cooldown"),
    );
    client.set_default("start_mining", json!({"ok": true}));
    client.set_default("stop_mining", json!({"ok": true}));
    client.set_default("take", json!({"ok": true}));

    // Cargo sequence: D-Fuel for pre-cast refuel + salves, then Grist Ore after tractor pull.
    let base_cargo = json!({
        "items": [
            {"item_id": 1000000000301u64, "type_id": 98667, "type_name": "D-Fuel", "is_fuel": true, "quantity": 30.0},
            {"item_id": 1000000000302u64, "type_name": "Thermal Salve", "quantity": 10.0}
        ]
    });
    for _ in 0..4 {
        client.push_reply("list_cargo", base_cargo.clone());
    }
    client.set_default(
        "list_cargo",
        json!({
            "items": [
                {"item_id": 1000000000301u64, "type_id": 98667, "type_name": "D-Fuel", "is_fuel": true, "quantity": 20.0},
                {"item_id": 1000000000302u64, "type_name": "Thermal Salve", "quantity": 10.0},
                {"item_id": 1000000000303u64, "type_name": "Grist Ore", "quantity": 12.0}
            ]
        }),
    );

    let mission = parse_mission_str(
        r#"[
            {"do": "cast", "point": [130000000000.0, 0.0, 0.0], "refuel": true},
            {"do": "harvest", "kind": "Grist", "stock": 100.0, "yields": {"Grist Ore": 10.0}, "max_cuts": 2, "cut_s": 2, "max_rock_s": 20},
            {"do": "cast", "point": [250000000000.0, 0.0, 0.0], "refuel": false}
        ]"#,
    )
    .unwrap();

    let hb = LeaseHeartbeat::new();
    let report = run_mission(
        &mut client,
        &mission,
        &RunOptions {
            poll_interval: Duration::ZERO,
            external_lease_renewer: true,
            heartbeat: Some(Arc::clone(&hb)),
            ..RunOptions::default()
        },
    )
    .await
    .expect("full Mission 1 live-wire replay must complete end-to-end");

    assert_eq!(report.steps.len(), 3);
    assert_eq!(report.steps[1].detail["cuts"], json!(1));
    assert_eq!(report.steps[1].detail["pieces_taken"], json!(1));
    assert_eq!(
        client
            .history()
            .iter()
            .filter(|c| c.command == "cast_commit")
            .count(),
        2,
        "both outbound and return casts must commit once each"
    );
    assert!(hb.is_alive(Duration::from_secs(5)));
}

#[test]
fn snapshot_sets_leaping_above_500_mps() {
    let ship_leaping = json!({
        "ball_id": "9000000000000000001",
        "in_space": true,
        "berthed": false,
        "position": [10_000.0, 0.0, 0.0],
        "speed": 2077.7,
        "max_speed": 2077.7,
        "solar_system_id": 30000001
    });
    let ship_sublight = json!({
        "ball_id": "9000000000000000001",
        "in_space": true,
        "berthed": false,
        "position": [10_000.0, 0.0, 0.0],
        "speed": 77.7,
        "max_speed": 77.7,
        "solar_system_id": 30000001
    });
    let temp = json!({"external": 2.7, "internal": 350.0, "overheat_at": 500.0});
    let shell = json!({"shell_points": 0.0, "shell_points_cap": 100.0});
    let vitals = json!({"capacitor": 200.0, "capacitor_capacity": 257.0, "fuel": 1000.0, "hull_damage": 0.0, "hull_hp": 2100.0});
    let ships = json!({"ships": []});

    let ws_leap = crate::safety::snapshot_from_values(
        &ship_leaping,
        &temp,
        &shell,
        &vitals,
        &ships,
        &SafetyLimits::default(),
    )
    .to_world_state(&[]);
    assert!(ws_leap.leaping, "speed > 500 m/s must set WorldState.leaping = true");

    let ws_sub = crate::safety::snapshot_from_values(
        &ship_sublight,
        &temp,
        &shell,
        &vitals,
        &ships,
        &SafetyLimits::default(),
    )
    .to_world_state(&[]);
    assert!(!ws_sub.leaping, "sublight speed must keep WorldState.leaping = false");
}

#[tokio::test]
async fn jump_gate_60km_away_waits_for_suppression_uses_multihop_and_jumps_cleanly() {
    let mut client = MockClient::new();
    seed_real_stillness_combat_env(&mut client, true);
    client.set_default("list_ships", json!({"count": 0, "ships": []}));
    client.set_default("list_nearby", json!({"objects": []}));
    client.set_default(
        "list_overview",
        json!({
            "objects": [{
                "ball_id": "9000000000000000777",
                "name": "Stargate (SYS.B)",
                "group_name": "Stargate",
                "distance": 60_000.0
            }]
        }),
    );

    // Initial get_direction is 60 km away; after multihop leap it is 1,200 m away.
    client.push_reply(
        "get_direction",
        json!({"direction": [1.0, 0.0, 0.0], "distance": 60_000.0, "centre_distance": 60_200.0}),
    );
    client.set_default(
        "get_direction",
        json!({"direction": [1.0, 0.0, 0.0], "distance": 1_200.0, "centre_distance": 1_400.0}),
    );

    // First get_flight_input simulates post-cast suppression ("the game took the ship"),
    // second clears suppression so multihop travel proceeds.
    client.push_reply(
        "get_flight_input",
        json!({"suppressed": true, "guided": {"flight": null, "last_end": "the game took the ship (docking, warp or a jump)"}}),
    );
    client.set_default(
        "get_flight_input",
        json!({"suppressed": false, "guided": {"flight": null}}),
    );

    // Ship moves from [0,0,0] to [58_200, 0, 0] after the leap hop, then jumps to system 30000002.
    let at_start = json!({
        "ball_id": "9000000000000000001",
        "in_space": true,
        "berthed": false,
        "position": [0.0, 0.0, 0.0],
        "speed": 0.0,
        "max_speed": 77.7,
        "solar_system_id": 30000001
    });
    let at_gate = json!({
        "ball_id": "9000000000000000001",
        "in_space": true,
        "berthed": false,
        "position": [58_200.0, 0.0, 0.0],
        "speed": 0.0,
        "max_speed": 77.7,
        "solar_system_id": 30000001
    });
    let post_jump_loading = json!({
        "ball_id": null,
        "in_space": true,
        "berthed": false,
        "position": null,
        "speed": null,
        "solar_system_id": 30000002
    });
    let post_jump_loaded = json!({
        "ball_id": "9000000000000000002",
        "in_space": true,
        "berthed": false,
        "position": [5_000.0, 0.0, 0.0],
        "speed": 0.0,
        "max_speed": 77.7,
        "solar_system_id": 30000002
    });
    // Preflight + execute_jump snap + multihop hop 1 snap + multihop flight poll snaps
    for _ in 0..4 {
        client.push_reply("get_ship_state", at_start.clone());
    }
    for _ in 0..4 {
        client.push_reply("get_ship_state", at_gate.clone());
    }
    client.push_reply("get_ship_state", post_jump_loading);
    client.set_default("get_ship_state", post_jump_loaded);
    client.set_default("jump", json!({"ok": true}));
    client.set_default("deactivate_module", json!({"ok": true}));

    let mission = parse_mission_str(r#"[{"do": "jump", "gate_to": "SYS.B"}]"#).unwrap();
    let rep = run_mission(
        &mut client,
        &mission,
        &RunOptions {
            poll_interval: Duration::ZERO,
            external_lease_renewer: true,
            ..RunOptions::default()
        },
    )
    .await
    .expect("60 km jump must wait for suppression, leap close, and jump cleanly");
    assert_eq!(rep.steps.len(), 1);
    assert!(
        client.history().iter().any(|c| c.command == "activate_module"),
        "60 km gate approach must engage Leap via travel_point_multihop"
    );
    assert!(
        client.history().iter().any(|c| c.command == "jump"),
        "must execute jump once within 2,500 m"
    );
}

#[test]
fn parked_ok_watches_parked_non_hostile_at_13km_but_refuses_hostiles_movers_and_within_5km() {
    use crate::overlay::{CastCapability, PilotProfile, PilotThreatTier};
    use crate::safety::{SafetyVerdict, evaluate_inflight, snapshot_from_values};

    let ship = json!({"in_space": true, "ball_id": "9000000000000000001", "position": [0.0, 0.0, 0.0], "speed": 0.0, "solar_system_id": 30000001});
    let temp = json!({"external": 2.7, "internal": 300.0, "overheat_at": 500.0});
    let shell = json!({"shell_points": 5.0, "shell_points_cap": 100.0});
    let vitals = json!({"capacitor": 200.0, "capacitor_capacity": 250.0, "fuel": 1000.0, "hull_damage": 0.0, "hull_hp": 2100.0});

    let limits = SafetyLimits {
        parked_ok: true,
        avoid_pilots: vec!["Known Raider".into()],
        pilot_profiles: vec![PilotProfile {
            name: "Ganker One".into(),
            tier: PilotThreatTier::Hunter,
            cast_ability: CastCapability::Casts,
            parked_radius_m: None,
            notes: String::new(),
        }],
        ..SafetyLimits::default()
    };

    // 1. Parked non-hostile at 13 km (gate traffic): allowed (watch-only).
    let parked_13km = snapshot_from_values(
        &ship,
        &temp,
        &shell,
        &vitals,
        &json!({"ships": [{"ball_id": "9000000000000000101", "pilot_id": 1000010, "pilot_name": "Neutral Gate", "npc": false, "distance": 13_000.0, "speed": 0.0}]}),
        &limits,
    );
    assert_eq!(evaluate_inflight(&parked_13km, 0.0, &limits), SafetyVerdict::Safe);

    // 2. Parked non-hostile within 1 km (under 5 km close floor): refused.
    let parked_1km = snapshot_from_values(
        &ship,
        &temp,
        &shell,
        &vitals,
        &json!({"ships": [{"ball_id": "9000000000000000102", "pilot_id": 1000011, "pilot_name": "Close Miner", "npc": false, "distance": 1_000.0, "speed": 0.0}]}),
        &limits,
    );
    assert!(!evaluate_inflight(&parked_1km, 0.0, &limits).is_safe());

    // 3. Moving pilot at 13 km: refused.
    let moving_13km = snapshot_from_values(
        &ship,
        &temp,
        &shell,
        &vitals,
        &json!({"ships": [{"ball_id": "9000000000000000103", "pilot_id": 1000012, "pilot_name": "Fast Pilot", "npc": false, "distance": 13_000.0, "speed": 65.0}]}),
        &limits,
    );
    assert!(!evaluate_inflight(&moving_13km, 0.0, &limits).is_safe());

    // 4. Parked Hunter at 60 km (beyond 25 km clearance): still refused via tiered profile.
    let hunter_60km = snapshot_from_values(
        &ship,
        &temp,
        &shell,
        &vitals,
        &json!({"ships": [{"ball_id": "9000000000000000104", "pilot_id": 1000013, "pilot_name": "Ganker One", "npc": false, "distance": 60_000.0, "speed": 0.0}]}),
        &limits,
    );
    assert!(!evaluate_inflight(&hunter_60km, 0.0, &limits).is_safe());
}

#[tokio::test]
async fn sunlit_jump_with_salves_certifies_and_zero_salve_uncertified_reports_exact_cause() {
    use crate::safety::{certify_jump_live, ensure_certified, snapshot_from_values};

    let ship = json!({"in_space": true, "ball_id": "9000000000000000001", "position": [10_000.0, 0.0, 0.0], "speed": 0.0, "solar_system_id": 30000001});
    let temp = json!({"external": 695.0, "internal": 340.0, "overheat_at": 500.0});
    let shell = json!({"shell_points": 5.0, "shell_points_cap": 100.0});
    let vitals = json!({"capacitor": 240.0, "capacitor_capacity": 257.0, "fuel": 1200.0, "hull_damage": 0.0, "hull_hp": 2100.0});
    let ships = json!({"ships": []});
    let snap = snapshot_from_values(&ship, &temp, &shell, &vitals, &ships, &SafetyLimits::default());

    let mut client = MockClient::new();
    seed_real_stillness_combat_env(&mut client, true);
    client.set_default("list_nearby", json!({"objects": []}));

    // With 12 Thermal Salves in cargo, sunlit Stargate jump certifies cleanly.
    let decision_ok = certify_jump_live(&mut client, &snap, &[]).await;
    assert!(
        ensure_certified("jump", decision_ok).is_ok(),
        "sunlit jump with 12 Thermal Salves aboard must certify"
    );

    // With 0 Thermal Salves and 0 occluders in 695 K sunlight, rejection explains exact failing condition.
    client.set_default("list_cargo", json!({"items": []}));
    let decision_err = certify_jump_live(&mut client, &snap, &[]).await;
    let err_msg = ensure_certified("jump", decision_err).unwrap_err().to_string();
    assert!(
        err_msg.contains("external=695 K") && err_msg.contains("occluders=0") && err_msg.contains("thermal_salves=0"),
        "uncertified rejection must report exact failing condition, got: {err_msg}"
    );
}

#[tokio::test]
async fn sunlit_goal_failed_seeks_shade_automatically_never_parks_sunlit() {
    let dir = temp_dir("goal_failed_shade");
    let stack_path = dir.join("stack.toml");
    let bad_mission = dir.join("bad_cast.json");
    std::fs::write(&bad_mission, r#"[{"do": "cast", "point": [100000.0, 0.0, 0.0]}]"#).unwrap();
    crate::stack::save_stack_file(
        &stack_path,
        &crate::stack::StackFile {
            format: 1,
            missions: vec![crate::stack::StackFileEntry {
                id: "fail-sunlit".into(),
                priority: 1,
                path: bad_mission.to_string_lossy().into_owned(),
                params: std::collections::BTreeMap::new(),
            }],
        },
    )
    .unwrap();

    let mut client = MockClient::new();
    seed_real_stillness_combat_env(&mut client, true);
    // Sunlit (695 K external, 340 K internal -> safe for now, no P0 heat trigger yet),
    // nearby rock occluder at 5 km for certified shade, and a fatal invalid_params on get_cast_quote.
    client.set_default("list_ships", json!({"count": 0, "ships": []}));
    client.set_default(
        "get_temperature",
        json!({"external": 695.0, "internal": 340.0, "overheat_at": 500.0, "state": "normal"}),
    );
    client.set_default(
        "get_vitals",
        json!({"capacitor": 240.0, "capacitor_capacity": 257.0, "fuel": 1200.0, "hull_damage": 0.0, "hull_hp": 2100.0}),
    );
    client.set_default(
        "get_cast_status",
        json!({"arrival": null, "charging": false, "phase": null, "plot": null}),
    );
    client.set_default(
        "list_nearby",
        json!({"objects": [{"ball_id": "9000000000000000501", "type_name": "Grist", "category_name": "Asteroid", "distance": 5_000.0}]}),
    );
    client.set_default(
        "get_direction",
        json!({"direction": [1.0, 0.0, 0.0], "distance": 5_000.0, "centre_distance": 5_200.0}),
    );
    client.push_error(
        "get_cast_quote",
        gmind_client::GameError::new(-32602, "invalid_params", "synthetic fatal mission error"),
    );

    let mut cfg = DaemonConfig::with_defaults(stack_path).unwrap();
    cfg.control_file = dir.join("control.json");
    cfg.status_file = dir.join("status.json");
    cfg.tick_interval = Duration::ZERO;
    cfg.max_ticks = 2;

    let _ = run_arbiter_daemon_session(
        &mut client,
        &cfg,
        &LocalOverlay::default(),
        &RunOptions {
            poll_interval: Duration::ZERO,
            limits: SafetyLimits {
                self_character_id: Some(1000001),
                ..SafetyLimits::default()
            },
            ..RunOptions::default()
        },
        0,
        EventSignals::new(),
        LeaseHeartbeat::new(),
    )
    .await
    .unwrap();

    assert!(
        client.history().iter().any(|c| c.command == "fly_to"),
        "after sunlit goal_failed, arbiter must immediately fly toward certified shade"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn cast_away_waits_out_cooldown_on_cold_space_before_falling_back_to_sunlit_site() {
    use crate::guard::cast_away;
    use ghost_world::safety_filter::WorldState;

    let mut client = MockClient::new();
    // First cold-space quote fails due to post-cast cooldown; second succeeds after wait.
    client.push_reply(
        "get_cast_quote",
        json!({"castable": false, "arrival": 1.0, "cooldown_s": 2.0, "landing_spread": 1000.0}),
    );
    client.set_default(
        "get_cast_quote",
        json!({"castable": true, "arrival": 1.0, "cooldown_s": 0.0, "landing_spread": 1000.0, "fuel_short": false}),
    );
    client.set_default("cast_plot", json!({"aligning": true}));
    client.set_default("cast_commit", json!({"pending": true}));
    client.push_reply(
        "get_cast_status",
        json!({"arrival": null, "charging": false, "phase": null, "plot": {"aligned": true, "off_rad": 0.0001}}),
    );
    client.set_default(
        "get_cast_status",
        json!({"arrival": {"outcome": "arrived"}, "charging": false, "phase": null, "plot": null}),
    );

    let ws = WorldState {
        pos: [10_000.0, 0.0, 0.0],
        sun_pos: [0.0, 0.0, 0.0],
        ..WorldState::default()
    };
    let label = cast_away(
        &mut client,
        &ws,
        &RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        },
    )
    .await
    .expect("cast_away must wait out cooldown and succeed on cold open space");

    assert!(
        label.starts_with("CastToColdSpace"),
        "must pick CastToColdSpace after cooldown wait instead of falling back to system sites, got: {label}"
    );
    assert!(
        !client.history().iter().any(|c| c.command == "list_cast_targets"),
        "must not query fallback list_cast_targets when cold space clears after cooldown"
    );
}

#[tokio::test]
async fn removing_mission_from_stack_manifest_interrupts_running_step_immediately() {
    let dir = temp_dir("manifest_drop_inflight");
    let stack_path = dir.join("stack.toml");
    // Empty manifest on disk while active_goal_id = "m-long-wait" simulates removing the mission
    // mid-step.
    crate::stack::save_stack_file(
        &stack_path,
        &crate::stack::StackFile {
            format: 1,
            missions: vec![],
        },
    )
    .unwrap();

    let mut client = MockClient::new();
    seed_real_stillness_combat_env(&mut client, true);
    client.set_default("list_ships", json!({"count": 0, "ships": []}));

    let steps = parse_mission_str(r#"[{"do": "wait", "seconds": 60}]"#).unwrap();
    let err = run_mission(
        &mut client,
        &steps,
        &RunOptions {
            poll_interval: Duration::ZERO,
            external_lease_renewer: true,
            stack_file: Some(stack_path),
            active_goal_id: Some("m-long-wait".into()),
            ..RunOptions::default()
        },
    )
    .await
    .expect_err("removing mission from stack.toml must interrupt running step immediately");

    assert!(
        err.to_string().contains("removed from stack manifest"),
        "unexpected error: {err:#}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
