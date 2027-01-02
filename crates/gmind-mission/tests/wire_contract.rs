#![allow(clippy::disallowed_methods)]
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

use gmind_mission::daemon::{DaemonConfig, EventSignals, LeaseHeartbeat};
use gmind_mission::mission::declared;
use gmind_mission::overlay::LocalOverlay;
use gmind_mission::runner::{RunOptions, run_mission, run_steps};
use gmind_mission::safety::SafetyLimits;
use gmind_mission::session::run_arbiter_daemon_session;
use gmind_mission::step::parse_mission_str;
use gmind_client::MockClient;
use serde_json::json;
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

/// A daemon that keeps its files in the folder of a test and leaves the user's own atlas and overlay alone.
fn daemon_in(dir: &std::path::Path, max_ticks: u64) -> DaemonConfig {
    DaemonConfig {
        control_file: dir.join("control.json"),
        status_file: dir.join("status.json"),
        atlas_path: Some(dir.join("atlas.json")),
        overlay_path: None,
        tick_interval: Duration::ZERO,
        max_ticks,
        ..DaemonConfig::with_defaults(dir.join("stack.toml")).unwrap()
    }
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
        json!({"external": 40.0, "internal": 371.1, "overheat_at": 500.0, "state": "normal"}),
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
                {"ball_id": "9000000000000000021", "name": "Empty Hull", "type_name": "Assembly", "npc": false, "owner_id": 1000002, "pilot_id": null, "distance": 300.0, "speed": 0.0, "attacking_me": false, "targeting_me": false}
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

    let cfg = daemon_in(&dir, 1);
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

#[tokio::test(start_paused = true)]
async fn live_wire_replay_frail_mycena_without_cast_gear_activates_real_leap_module() {
    let dir = temp_dir("frail_leap");
    let mut client = MockClient::new();
    seed_real_stillness_combat_env(&mut client, false);
    client.set_default(
        "get_cast_status",
        json!({"arrival": null, "charging": false, "phase": null, "plot": null}),
    );

    // The nose is already on the line the escape takes, which the ship looks at twice.
    client.set_default(
        "get_flight_input",
        json!({"forward": [0.0, 0.0, -1.0], "guided": {"flight": "fly_to"}}),
    );

    let cfg = DaemonConfig { tick_interval: Duration::from_secs(1), ..daemon_in(&dir, 2) };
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
    // The rock, and the piece that is gone when it is aboard.
    client.set_default("get_direction", json!({"direction": [1.0, 0.0, 0.0], "distance": 1_200.0, "centre_distance": 1_300.0}));
    client.push_reply("get_direction", json!({"direction": [1.0, 0.0, 0.0], "distance": 1_200.0, "centre_distance": 1_300.0}));
    let gone = gmind_client::GameError::new(-32000, "game_error", "No object 9000000000000000041 near your ship");
    client.push_error("get_direction", gone);
    client.set_default("get_collision_shapes", json!({"shapes": []}));

    // Step 0 refuels first, as the quote does not tell how much the cast takes: first load pending: true, second hits
    // CustomNotify (bays now full).
    client.push_reply(
        "refuel",
        json!({"issued": true, "item_id": 1000000000301u64, "loads": 1, "pending": true, "requested": 30}),
    );
    client.push_error(
        "refuel",
        gmind_client::GameError::new(-32000, "game_error", "The game refused it (CustomNotify)"),
    );

    // Cast quotes: step 0 ready immediately, before its refuel and after it; step 2 hits post-cast cooldown_s first then
    // ready.
    for _ in 0..2 {
        client.push_reply(
            "get_cast_quote",
            json!({"arrival": 1.0, "castable": true, "cooldown_s": 0.0, "landing_spread": 8.2, "external_k": 2.7}),
        );
    }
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

    // Step 1 harvest: empty post-cast grid once -> rock appears -> start_mining cooldown -> ore piece -> aboard.
    client.push_wait("object_added", false).push_wait("object_added", true);
    client.push_reply("list_nearby", json!({"objects": []}));
    client.push_reply(
        "list_nearby",
        json!({"objects": [{"ball_id": "9000000000000000040", "type_name": "Grist", "group_name": "Asteroid", "distance": 1_200.0}]}),
    );
    // The look for the next rock during the cut finds none.
    client.push_reply("list_nearby", json!({"objects": []}));
    client.push_reply(
        "list_nearby",
        json!({"objects": [{"ball_id": "9000000000000000041", "type_name": "Grist Ore", "group_name": "Ore", "distance": 800.0}]}),
    );
    client.set_default("list_nearby", json!({"objects": []}));

    client.push_error(
        "start_mining",
        gmind_client::GameError::new(-32000, "game_error", "No fitted module can mine right now: module cooldown"),
    );
    client.set_default("start_mining", json!({"ok": true}));
    client.set_default("stop_mining", json!({"ok": true}));
    client.set_default("take", json!({"ok": true}));

    // Cargo sequence: D-Fuel for the refuels round the cast + salves, then Grist Ore once the piece is aboard.
    let base_cargo = json!({
        "items": [
            {"item_id": 1000000000301u64, "type_id": 98667, "type_name": "D-Fuel", "is_fuel": true, "quantity": 30.0},
            {"item_id": 1000000000302u64, "type_name": "Thermal Salve", "quantity": 10.0}
        ]
    });
    for _ in 0..9 {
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

    let report = run_steps(
        &mut client,
        &mission,
        &RunOptions {
            poll_interval: Duration::ZERO,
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

    let ws_leap = gmind_mission::safety::snapshot_from_values(
        &ship_leaping,
        &temp,
        &shell,
        &vitals,
        &ships,
        &SafetyLimits::default(),
    )
    .to_world_state(&[]);
    assert!(ws_leap.leaping, "speed > 500 m/s must set WorldState.leaping = true");

    let ws_sub = gmind_mission::safety::snapshot_from_values(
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
        // (the nose is on the line that passes 2 km beside the gate, whose ball has a radius of 200 m)
        json!({"suppressed": false, "forward": [0.999_332, 0.0, 0.036_545], "guided": {"flight": null}}),
    );

    // Ship moves 59 km along that line with the leap hop, to 2.3 km from the ball, then jumps to system 30000002.
    let at_start = json!({
        "ball_id": "9000000000000000001",
        "in_space": true,
        "berthed": false,
        "position": [0.0, 0.0, 0.0],
        "speed": 0.0,
        "max_speed": 77.7,
        "solar_system_id": 30000001
    });
    let at_gate_leaping = json!({
        "ball_id": "9000000000000000001",
        "in_space": true,
        "berthed": false,
        "position": [58_960.6, 0.0, 2_156.1],
        "speed": 0.0,
        "max_speed": 6_996.0,
        "solar_system_id": 30000001
    });
    let at_gate = json!({
        "ball_id": "9000000000000000001",
        "in_space": true,
        "berthed": false,
        "position": [58_960.6, 0.0, 2_156.1],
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
    // Until about the look that engages the Leap, then one look arriving under Leap speed, then
    // after the Leap is released until the jump. Both places are on the line, so the nose points
    // along it from either.
    for _ in 0..6 {
        client.push_reply("get_ship_state", at_start.clone());
    }
    client.push_reply("get_ship_state", at_gate_leaping);
    for _ in 0..5 {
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
    use gmind_mission::overlay::{CastCapability, PilotProfile, PilotThreatTier};
    use gmind_mission::exec::gate::evaluate_step_safety;
    use gmind_mission::safety::{SafetyVerdict, snapshot_from_values};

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
            hours_played: None,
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
    assert_eq!(evaluate_step_safety(&parked_13km, 0.0, &limits, None, None), SafetyVerdict::Safe);

    // 2. Parked non-hostile within 1 km (under 5 km close floor): refused.
    let parked_1km = snapshot_from_values(
        &ship,
        &temp,
        &shell,
        &vitals,
        &json!({"ships": [{"ball_id": "9000000000000000102", "pilot_id": 1000011, "pilot_name": "Close Miner", "npc": false, "distance": 1_000.0, "speed": 0.0}]}),
        &limits,
    );
    assert!(!evaluate_step_safety(&parked_1km, 0.0, &limits, None, None).is_safe());

    // 3. Moving pilot at 13 km: refused.
    let moving_13km = snapshot_from_values(
        &ship,
        &temp,
        &shell,
        &vitals,
        &json!({"ships": [{"ball_id": "9000000000000000103", "pilot_id": 1000012, "pilot_name": "Fast Pilot", "npc": false, "distance": 13_000.0, "speed": 65.0}]}),
        &limits,
    );
    assert!(!evaluate_step_safety(&moving_13km, 0.0, &limits, None, None).is_safe());

    // 4. Parked Hunter at 60 km (beyond 25 km clearance): still refused via tiered profile.
    let hunter_60km = snapshot_from_values(
        &ship,
        &temp,
        &shell,
        &vitals,
        &json!({"ships": [{"ball_id": "9000000000000000104", "pilot_id": 1000013, "pilot_name": "Ganker One", "npc": false, "distance": 60_000.0, "speed": 0.0}]}),
        &limits,
    );
    assert!(!evaluate_step_safety(&hunter_60km, 0.0, &limits, None, None).is_safe());
}

#[tokio::test]
async fn sunlit_jump_with_salves_certifies_and_zero_salve_uncertified_reports_exact_cause() {
    use gmind_mission::safety::{certify_jump_live, ensure_certified, snapshot_from_values};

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
async fn shaded_jump_checks_far_gate_sun_with_pilot_injuries() {
    use ghost_world::atlas::{Atlas, AtlasLandmark};
    use gmind_mission::safety::{certify_jump_live_to, ensure_certified, snapshot_from_values};

    let make_snap = |shell_points: f64, fuel: f64| {
        let ship = json!({"in_space": true, "ball_id": "9000000000000000001", "position": [10_000.0, 0.0, 0.0], "speed": 0.0, "solar_system_id": 30000001});
        let temp = json!({"external": 2.7, "internal": 340.0, "overheat_at": 500.0});
        let shell = json!({"shell_points": shell_points, "shell_points_cap": 100.0});
        let vitals = json!({"capacitor": 240.0, "capacitor_capacity": 257.0, "fuel": fuel, "hull_damage": 0.0, "hull_hp": 2100.0});
        let ships = json!({"ships": []});
        snapshot_from_values(&ship, &temp, &shell, &vitals, &ships, &SafetyLimits::default())
    };

    let mut atlas = Atlas::default();
    let origin = atlas.system_mut(30000001);
    origin.system_name = "SYS-ORIGIN".into();

    // Hot destination: return gate at 1e10 m with frostline_m = (700/150)^2 * 1e10 => ~700 K.
    let hot = atlas.system_mut(30000002);
    hot.system_name = "SYS-HOT".into();
    hot.record_stars(&[[0.0, 0.0, 0.0]], 1_000);
    hot.frostline_m = Some((700.0_f64 / 150.0).powi(2) * 1.0e10);
    hot.record_landmark(AtlasLandmark {
        kind: "gate".into(),
        name: "Stargate (SYS-ORIGIN)".into(),
        position: [1.0e10, 0.0, 0.0],
        radius_m: None,
        to_system_id: Some(30000001),
        to_system_name: Some("SYS-ORIGIN".into()),
        frostline_m: None,
        sun_frostline_m: None,
    });

    // Cold destination: return gate at frostline => ~150 K.
    let cold = atlas.system_mut(30000003);
    cold.system_name = "SYS-COLD".into();
    cold.record_stars(&[[0.0, 0.0, 0.0]], 1_000);
    cold.frostline_m = Some(1.0e10);
    cold.record_landmark(AtlasLandmark {
        kind: "gate".into(),
        name: "Stargate (SYS-ORIGIN)".into(),
        position: [1.0e10, 0.0, 0.0],
        radius_m: None,
        to_system_id: Some(30000001),
        to_system_name: Some("SYS-ORIGIN".into()),
        frostline_m: None,
        sun_frostline_m: None,
    });

    let mut client = MockClient::new();
    client.set_default("list_cargo", json!({"items": []}));

    // 95 injuries, 0 salves, 700 K far gate, no known shade, no fuel to cast out -> refused with reason.
    let hurt_no_fuel = make_snap(95.0, 0.0);
    let err = ensure_certified(
        "jump",
        certify_jump_live_to(&mut client, &hurt_no_fuel, &[], Some(&atlas), Some("SYS-HOT"), false).await,
    )
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("700 K") && err.contains("shell=95.0/100.0") && err.contains("thermal_salves=0"),
        "expected far-gate refusal reason, got: {err}"
    );

    // Same ship with 10 injuries -> allowed.
    let light_injuries = make_snap(10.0, 0.0);
    assert!(
        ensure_certified(
            "jump",
            certify_jump_live_to(&mut client, &light_injuries, &[], Some(&atlas), Some("SYS-HOT"), false).await,
        )
        .is_ok(),
        "10-injury ship should be allowed into 700 K far gate"
    );

    // Same 95-injury ship with Thermal Salves -> allowed.
    client.set_default(
        "list_cargo",
        json!({"items": [{"type_name": "Thermal Salve", "quantity": 12}]}),
    );
    assert!(
        ensure_certified(
            "jump",
            certify_jump_live_to(&mut client, &hurt_no_fuel, &[], Some(&atlas), Some("SYS-HOT"), false).await,
        )
        .is_ok(),
        "95-injury ship with salves should be allowed into 700 K far gate"
    );
    client.set_default("list_cargo", json!({"items": []}));

    // Same 95-injury ship with fuel for a cast out -> allowed.
    let hurt_with_fuel = make_snap(95.0, 500.0);
    assert!(
        ensure_certified(
            "jump",
            certify_jump_live_to(&mut client, &hurt_with_fuel, &[], Some(&atlas), Some("SYS-HOT"), false).await,
        )
        .is_ok(),
        "95-injury ship with fuel to cast out should be allowed into 700 K far gate"
    );

    // Same 95-injury ship into a cold system -> allowed.
    assert!(
        ensure_certified(
            "jump",
            certify_jump_live_to(&mut client, &hurt_no_fuel, &[], Some(&atlas), Some("SYS-COLD"), false).await,
        )
        .is_ok(),
        "95-injury ship should be allowed into a cold system"
    );

    // Same 95-injury ship into an unknown system -> allowed.
    assert!(
        ensure_certified(
            "jump",
            certify_jump_live_to(&mut client, &hurt_no_fuel, &[], Some(&atlas), Some("SYS-UNKNOWN"), false).await,
        )
        .is_ok(),
        "95-injury ship should be allowed into an unknown system"
    );

    // An escape through a gate is never refused for far-gate sun/injuries.
    assert!(
        ensure_certified(
            "jump",
            certify_jump_live_to(&mut client, &hurt_no_fuel, &[], Some(&atlas), Some("SYS-HOT"), true).await,
        )
        .is_ok(),
        "escape through a gate must never be refused for far-gate sun/injuries"
    );
}

#[tokio::test]
async fn sunlit_goal_failed_seeks_shade_automatically_never_parks_sunlit() {
    let dir = temp_dir("goal_failed_shade");
    let stack_path = dir.join("stack.toml");
    let bad_mission = dir.join("bad_cast.json");
    std::fs::write(&bad_mission, declared(r#"[{"do": "cast", "point": [100000.0, 0.0, 0.0]}]"#)).unwrap();
    gmind_mission::stack::save_stack_file(
        &stack_path,
        &gmind_mission::stack::StackFile {
            format: 1,
            missions: vec![gmind_mission::stack::StackFileEntry {
                assignment_id: None,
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

    let cfg = daemon_in(&dir, 2);

    let _ = run_arbiter_daemon_session(
        &mut client,
        &cfg,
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
    use gmind_mission::guard::cast_away;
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
    gmind_mission::stack::save_stack_file(
        &stack_path,
        &gmind_mission::stack::StackFile {
            format: 1,
            missions: vec![],
        },
    )
    .unwrap();

    let mut client = MockClient::new();
    seed_real_stillness_combat_env(&mut client, true);
    client.set_default("list_ships", json!({"count": 0, "ships": []}));

    let steps = parse_mission_str(r#"[{"do": "flight", "to": "point", "point": [20000, 0, 0]}]"#).unwrap();
    let err = run_steps(
        &mut client,
        &steps,
        &RunOptions {
            poll_interval: Duration::ZERO,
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

#[tokio::test]
async fn sigils_point_cast_splits_on_miss_risk_and_refuses_caustics_or_system_edge() {
    // 1. Long hop with 18% miss risk splits into two shorter midpoint legs that both quote clean.
    let mut client = MockClient::new();
    seed_real_stillness_combat_env(&mut client, true);
    client.set_default("list_ships", json!({"count": 0, "ships": []}));
    client.set_default(
        "get_ship_state",
        json!({
            "ball_id": "9000000000000000001",
            "in_space": true,
            "position": [0.0, 0.0, 0.0],
            "solar_system_id": 30000001,
            "speed": 0.0
        }),
    );
    client.push_reply(
        "get_cast_quote",
        json!({"castable": true, "arrival": 0.99, "miss_chance": 0.18, "landing_spread": 500.0, "external_k": 3.0}),
    );
    client.set_default(
        "get_cast_quote",
        json!({"castable": true, "arrival": 1.0, "miss_chance": 0.0, "landing_spread": 50.0, "external_k": 3.0}),
    );
    // Two legs: each aligns then lands.
    for _ in 0..2 {
        client.push_reply(
            "get_cast_status",
            json!({"arrival": null, "charging": false, "phase": null, "plot": {"aligned": true, "aligning": true, "off_rad": 0.0001}}),
        );
        client.push_reply(
            "get_cast_status",
            json!({"arrival": {"outcome": "arrived"}, "charging": false, "phase": null, "plot": null}),
        );
    }

    let steps = parse_mission_str(r#"[{"do": "cast", "point": [100000.0, 0.0, 0.0], "refuel": false}]"#).unwrap();
    let report = run_steps(
        &mut client,
        &steps,
        &RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        },
    )
    .await
    .expect("long point hop with miss_chance must split into two clean midpoint legs");
    assert_eq!(report.steps[0].detail["split"], true);
    assert_eq!(report.steps[0].detail["legs"], 2);
    let plots: Vec<_> = client
        .history()
        .iter()
        .filter(|c| c.command == "cast_plot")
        .collect();
    assert_eq!(plots.len(), 2, "expected 2 midpoint cast_plot calls");
    assert!((plots[0].arguments["x"].as_f64().unwrap() - 50_000.0).abs() < 1.0);
    assert!((plots[1].arguments["x"].as_f64().unwrap() - 100_000.0).abs() < 1.0);

    // 2. Point hop past the system's edge (`within_system: false`) must be refused directly
    //    without splitting or committing into the Caustics.
    let mut edge_client = MockClient::new();
    seed_real_stillness_combat_env(&mut edge_client, true);
    edge_client.set_default("list_ships", json!({"count": 0, "ships": []}));
    edge_client.set_default(
        "get_cast_quote",
        json!({"castable": true, "arrival": 1.0, "within_system": false, "caustics": true}),
    );
    let err = run_steps(
        &mut edge_client,
        &steps,
        &RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        },
    )
    .await
    .expect_err("point hop crossing system edge must be refused");
    assert!(err.to_string().contains("LeavesSystem"), "unexpected error: {err:#}");
    assert!(
        !edge_client.history().iter().any(|c| c.command == "cast_plot"),
        "refused system-edge cast must never call cast_plot"
    );
}

#[tokio::test]
async fn sigils_cold_space_escape_steps_inward_when_outer_rings_cross_system_edge() {
    use gmind_mission::guard::cast_to_cold_space;
    use ghost_world::safety_filter::WorldState;

    let mut client = MockClient::new();
    client.set_default("list_ships", json!({"ships": []}));
    // 300 Gm crosses system edge, 200 Gm has Caustics miss risk, 100 Gm quotes clean.
    client.push_reply(
        "get_cast_quote",
        json!({"castable": true, "arrival": 1.0, "within_system": false, "landing_spread": 500.0}),
    );
    client.push_reply(
        "get_cast_quote",
        json!({"castable": true, "arrival": 0.99, "miss_chance": 0.25, "landing_spread": 500.0}),
    );
    client.set_default(
        "get_cast_quote",
        json!({"castable": true, "arrival": 1.0, "within_system": true, "miss_chance": 0.0, "landing_spread": 500.0, "fuel_short": false}),
    );
    client.set_default("cast_plot", json!({"aligning": true}));
    client.set_default("cast_commit", json!({"pending": true}));
    client.push_reply(
        "get_cast_status",
        json!({"arrival": null, "charging": false, "phase": null, "plot": {"aligned": true, "aligning": true, "off_rad": 0.0001}}),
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
    let pt = cast_to_cold_space(
        &mut client,
        &ws,
        &RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        },
    )
    .await
    .expect("cast_to_cold_space must step down to 100 Gm ring inside system edge");

    let dist = ghost_world::shapes::norm(ghost_world::shapes::sub(pt, ws.pos));
    assert!(
        (72_000_000_000.0..=118_000_000_000.0).contains(&dist),
        "expected varied 100 Gm ring (72..=118 Gm) after skipping 300 Gm and 200 Gm bands, got {dist:.0} m"
    );
    let quotes = client
        .history()
        .iter()
        .take_while(|c| c.command != "cast_plot")
        .filter(|c| c.command == "get_cast_quote")
        .count();
    assert_eq!(
        quotes, 3,
        "should skip remaining directions on too-far rings (1 quote per ring: 300 -> 200 -> 100 Gm)"
    );
}

#[tokio::test]
async fn sigils_shielded_and_not_aligning_casts_fail_fast() {
    use gmind_mission::guard::cast_away;
    use ghost_world::safety_filter::WorldState;

    // 1. Displacement Shield active in get_cast_quote -> cast_away aborts immediately after 1 quote.
    let mut shielded_client = MockClient::new();
    shielded_client.set_default(
        "get_cast_quote",
        json!({"castable": false, "why_not": "Active Displacement Shield prevents casting"}),
    );
    let ws = WorldState {
        pos: [10_000.0, 0.0, 0.0],
        sun_pos: [0.0, 0.0, 0.0],
        ..WorldState::default()
    };
    let err = cast_away(
        &mut shielded_client,
        &ws,
        &RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        },
    )
    .await
    .expect_err("shielded cast_away must fail fast");
    assert!(err.to_string().contains("Displacement Shield"));
    assert_eq!(
        shielded_client
            .history()
            .iter()
            .filter(|c| c.command == "get_cast_quote")
            .count(),
        1,
        "must stop immediately on shield refusal instead of probing every fallback target"
    );

    // 2. `plot.aligning == false` persisting after one replot aborts cleanly instead of spinning 60 polls.
    let mut stall_client = MockClient::new();
    seed_real_stillness_combat_env(&mut stall_client, true);
    stall_client.set_default("list_ships", json!({"count": 0, "ships": []}));
    stall_client.set_default("cast_abort", json!({"ok": true}));
    stall_client.set_default(
        "get_cast_status",
        json!({"arrival": null, "charging": false, "phase": null, "plot": {"aligned": false, "aligning": false, "off_rad": 1.2}}),
    );
    let steps = parse_mission_str(r#"[{"do": "cast", "point": [50000.0, 0.0, 0.0], "refuel": false}]"#).unwrap();
    let err = run_steps(
        &mut stall_client,
        &steps,
        &RunOptions {
            poll_interval: Duration::ZERO,
            max_flight_polls: 60,
            ..RunOptions::default()
        },
    )
    .await
    .expect_err("persistent aligning=false must abort fast");
    assert!(err.to_string().contains("not aligning"), "unexpected error: {err:#}");
    let status_polls = stall_client
        .history()
        .iter()
        .filter(|c| c.command == "get_cast_status")
        .count();
    assert!(
        status_polls <= 4,
        "must abort after 3 aligning=false polls, polled {status_polls} times"
    );
}

#[test]
fn sigils_contact_tracker_derives_speed_when_list_ships_omits_other_ship_speed() {
    use gmind_mission::daemon::ContactTracker;
    use gmind_mission::safety::snapshot_from_values;

    let limits = SafetyLimits {
        parked_ok: true,
        ..SafetyLimits::default()
    };
    let overlay = LocalOverlay::default();
    let mut tracker = ContactTracker::default();

    let ship_state = json!({
        "in_space": true,
        "ball_id": "self-1",
        "position": [0.0, 0.0, 0.0],
        "speed": 0.0,
        "solar_system_id": 30000001
    });
    let temp = json!({"external": 2.7, "internal": 150.0, "overheat_at": 500.0});
    let shell = json!({"shell_points": 0.0, "shell_points_cap": 100.0});
    let vitals = json!({"hull_hp": 2000.0, "hull_damage": 0.0});

    // Tick 1: other player at 18 km (inside 25 km clearance, outside 15 km FCU immediate-evade),
    // `speed` omitted (Sigils 0.8.3.0), resolved 3D pos [0, 18000, 0].
    let ships1 = json!({
        "ships": [
            {"ball_id": "p-moving", "npc": false, "pilot_name": "Rover", "distance": 18_000.0}
        ]
    });
    let snap1 = snapshot_from_values(&ship_state, &temp, &shell, &vitals, &ships1, &limits);
    assert!(!snap1.all_players[0].speed_known);
    let mut ws1 = snap1.to_world_state(&[]);
    ws1.nearby_players[0].pos = [0.0, 18_000.0, 0.0];
    let emitted1 = tracker.evaluate_tick(&snap1, &limits, &overlay, &mut ws1, None);
    assert_eq!(emitted1, 1);

    // Tick 2: same 18 km radial distance (moving tangentially!) -> 3D pos moved 400 m laterally.
    let snap2 = snapshot_from_values(&ship_state, &temp, &shell, &vitals, &ships1, &limits);
    let mut ws2 = snap2.to_world_state(&[]);
    ws2.nearby_players[0].pos = [400.0, 18_000.0, 0.0];
    let emitted2 = tracker.evaluate_tick(&snap2, &limits, &overlay, &mut ws2, None);
    assert!(
        ws2.nearby_players[0].speed_mps >= 25.0,
        "ContactTracker must derive 3D tangential speed when list_ships omits speed, got {:.1} m/s",
        ws2.nearby_players[0].speed_mps
    );
    assert_eq!(
        emitted2, 1,
        "moving player within clearance must escalate from Watch to Evade on tick 2"
    );
}

#[tokio::test]
async fn sigils_refuel_prefers_higher_impulse_d_fuel_and_falls_back_to_array_stack() {
    use gmind_mission::exec::dock::{FuelWanted, execute_refuel};

    let mut client = MockClient::new();
    client.set_default("get_vitals", json!({"fuel": 400.0, "fuel_capacity": 1400.0}));
    client.set_default(
        "list_cargo",
        json!({
            "items": [
                {"item_id": 1000000000801u64, "type_id": 98667, "type_name": "Array D-Fuel", "fuel_impulse": 12.6, "quantity": 500.0},
                {"item_id": 1000000000802u64, "type_id": 98667, "type_name": "D-Fuel", "fuel_impulse": 21.0, "quantity": 300.0}
            ]
        }),
    );
    // Bays currently hold Array D-Fuel, so refined 21.0 stack returns loads: 0; Array stack loads cleanly.
    client.push_reply("refuel", json!({"loads": 0, "pending": false}));
    client.push_reply("refuel", json!({"loads": 1, "pending": false}));
    client.push_reply("get_vitals", json!({"fuel": 400.0, "fuel_capacity": 1400.0}));
    client.push_reply("get_vitals", json!({"fuel": 400.0, "fuel_capacity": 1400.0}));
    client.push_reply("get_vitals", json!({"fuel": 400.0, "fuel_capacity": 1400.0}));
    client.push_reply("get_vitals", json!({"fuel": 1400.0, "fuel_capacity": 1400.0}));

    let options = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
    let res = execute_refuel(&mut client, FuelWanted::default(), &options, None)
        .await
        .expect("refuel must try refined 21.0 stack first, then fall back to 12.6 Array stack");

    assert_eq!(res["loads"], 1);
    let refuel_ids: Vec<u64> = client
        .history()
        .iter()
        .filter(|c| c.command == "refuel")
        .filter_map(|c| c.arguments["item_id"].as_u64())
        .collect();
    assert_eq!(
        refuel_ids,
        vec![1000000000802u64, 1000000000801u64],
        "expected refined D-Fuel (21.0) first, then Array D-Fuel (12.6) fallback"
    );
}

#[tokio::test]
async fn no_mission_destroys_the_ship_or_uses_the_wallet_through_a_raw_call() {
    use gmind_mission::lint::{LintOptions, lint_steps};

    for command in ["self_destruct", "sign_dapp_message", "sign_dapp_transaction", "exchange_currency"] {
        let steps = json!([{"do": "call", "command": command, "arguments": {}}]).to_string();
        let steps = parse_mission_str(&steps).unwrap();
        let report = lint_steps(steps.clone(), LintOptions { strict: false });
        assert!(
            report.has_errors() && report.diagnostics.iter().any(|d| d.code == "forbidden_command"),
            "lint must emit a hard error for {command} even without --strict"
        );

        let mut client = MockClient::new();
        seed_real_stillness_combat_env(&mut client, true);
        client.set_default("list_ships", json!({"count": 0, "ships": []}));
        let options = RunOptions { allow_raw_call: true, poll_interval: Duration::ZERO, ..RunOptions::default() };
        let err = run_mission(&mut client, &steps, &options).await.unwrap_err();
        assert!(format!("{err:#}").contains("unconditionally forbidden"), "{err:#}");
        assert!(!client.history().iter().any(|c| c.command == command), "{command} must never reach the game");
    }
}

#[tokio::test]
async fn build_3871971_break_chance_break_warning_held_still_locus_and_other_fuel() {
    use gmind_mission::exec::dock::{FuelWanted, execute_refuel};
    use gmind_mission::guard::cast_away;
    use ghost_world::safety_filter::WorldState;

    // 1. A miss chance splits a long point hop into 2 legs, and a self-turning Emitter (`aligning: false` with
    //    decreasing `off_rad`) still aligns cleanly.
    let mut split_client = MockClient::new();
    seed_real_stillness_combat_env(&mut split_client, true);
    split_client.set_default("list_ships", json!({"count": 0, "ships": []}));
    split_client.set_default(
        "get_ship_state",
        json!({
            "ball_id": "9000000000000000001",
            "in_space": true,
            "position": [0.0, 0.0, 0.0],
            "solar_system_id": 30000001,
            "speed": 0.0
        }),
    );
    split_client.push_reply(
        "get_cast_quote",
        json!({
            "castable": true,
            "arrival": 1.0,
            "miss_chance": 0.15,
            "break_chance": null,
            "break_warning": null,
            "landing_spread": 200.0,
            "external_k": 3.0
        }),
    );
    split_client.set_default(
        "get_cast_quote",
        json!({
            "castable": true,
            "arrival": 1.0,
            "break_chance": 0.0,
            "break_warning": false,
            "landing_spread": 40.0,
            "external_k": 3.0
        }),
    );
    // Leg 1: self-turning emitter reports aligning=false while off_rad drops 0.8 -> 0.3 -> aligned=true.
    split_client.push_reply(
        "get_cast_status",
        json!({"arrival": null, "charging": false, "phase": null, "plot": {"aligned": false, "aligning": false, "off_rad": 0.8}}),
    );
    split_client.push_reply(
        "get_cast_status",
        json!({"arrival": null, "charging": false, "phase": null, "plot": {"aligned": false, "aligning": false, "off_rad": 0.3}}),
    );
    split_client.push_reply(
        "get_cast_status",
        json!({"arrival": null, "charging": false, "phase": null, "plot": {"aligned": true, "aligning": false, "off_rad": 0.01}}),
    );
    split_client.push_reply(
        "get_cast_status",
        json!({"arrival": {"outcome": "arrived", "where": "destination", "caught_by": null, "short": 0.0, "off_m": 12.0}, "charging": false, "phase": null, "plot": null}),
    );
    // Leg 2: aligns immediately and arrives.
    split_client.push_reply(
        "get_cast_status",
        json!({"arrival": null, "charging": false, "phase": null, "plot": {"aligned": true, "aligning": true, "off_rad": 0.001}}),
    );
    split_client.push_reply(
        "get_cast_status",
        json!({"arrival": {"outcome": "arrived", "where": "destination", "caught_by": null, "short": 0.0, "off_m": 8.0}, "charging": false, "phase": null, "plot": null}),
    );

    let steps =
        parse_mission_str(r#"[{"do": "cast", "point": [100000.0, 0.0, 0.0], "refuel": false}]"#)
            .unwrap();
    let rep = run_steps(
        &mut split_client,
        &steps,
        &RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        },
    )
    .await
    .expect("a point hop that may miss must split and tolerate self-turning emitters");
    assert_eq!(rep.steps[0].detail["split"], true);
    assert_eq!(rep.steps[0].detail["legs"], 2);

    // 2. Build 3871971 `outcome: "locus"` with `caught_by: "locus"` must fail the cast step.
    let mut locus_client = MockClient::new();
    seed_real_stillness_combat_env(&mut locus_client, true);
    locus_client.set_default("list_ships", json!({"count": 0, "ships": []}));
    locus_client.push_reply(
        "get_cast_status",
        json!({"arrival": null, "charging": false, "phase": null, "plot": {"aligned": true, "aligning": true, "off_rad": 0.001}}),
    );
    locus_client.push_reply(
        "get_cast_status",
        json!({
            "arrival": {
                "outcome": "locus",
                "caught_by": "locus",
                "where": "system",
                "solar_system_id": 30000001,
                "short": 0.0,
                "off_m": 0.0,
                "text": "Caught by Locus"
            },
            "charging": false,
            "phase": {"name": "landing", "left_s": 0.0},
            "plot": null
        }),
    );
    let err = run_steps(
        &mut locus_client,
        &steps,
        &RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        },
    )
    .await
    .expect_err("outcome=locus must be treated as a failed cast landing");
    assert!(
        err.to_string().contains("locus"),
        "expected locus failure reason, got: {err:#}"
    );

    // 3. Build 3871971 `cast_plot` failing with `held_still` aborts cast_away immediately.
    let mut held_client = MockClient::new();
    held_client.set_default(
        "get_cast_quote",
        json!({"castable": true, "arrival": 1.0, "break_chance": 0.0, "break_warning": false, "landing_spread": 100.0}),
    );
    held_client.push_error(
        "cast_plot",
        gmind_client::GameError::new(
            -32000,
            "held_still",
            "Mass Displacement Shield holds the ship still",
        ),
    );
    let ws = WorldState {
        pos: [10_000.0, 0.0, 0.0],
        sun_pos: [0.0, 0.0, 0.0],
        ..WorldState::default()
    };
    let err = cast_away(
        &mut held_client,
        &ws,
        &RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        },
    )
    .await
    .expect_err("held_still on cast_plot must abort cast_away immediately");
    assert!(
        err.to_string().contains("held_still"),
        "expected held_still error, got: {err:#}"
    );
    assert_eq!(
        held_client
            .history()
            .iter()
            .filter(|c| c.command == "cast_plot")
            .count(),
        1,
        "must not retry other cast_away targets while held_still"
    );

    // 4. Build 3871971 `refuel` error `other_fuel` skips incompatible stack and loads matching stack.
    let mut fuel_client = MockClient::new();
    fuel_client.set_default("get_vitals", json!({"fuel": 500.0, "fuel_capacity": 1400.0}));
    fuel_client.set_default(
        "list_cargo",
        json!({
            "items": [
                {"item_id": 1000000000901u64, "type_id": 98667, "type_name": "Array D-Fuel", "fuel_impulse": 12.6, "quantity": 600.0},
                {"item_id": 1000000000902u64, "type_id": 98667, "type_name": "D-Fuel", "fuel_impulse": 21.0, "quantity": 400.0}
            ]
        }),
    );
    fuel_client.push_error(
        "refuel",
        gmind_client::GameError::new(
            -32000,
            "other_fuel",
            "every bay with room holds another fuel",
        ),
    );
    fuel_client.push_reply("refuel", json!({"loads": 1, "pending": false}));
    fuel_client.push_reply("get_vitals", json!({"fuel": 500.0, "fuel_capacity": 1400.0}));
    fuel_client.push_reply("get_vitals", json!({"fuel": 500.0, "fuel_capacity": 1400.0}));
    fuel_client.push_reply("get_vitals", json!({"fuel": 500.0, "fuel_capacity": 1400.0}));
    fuel_client.push_reply("get_vitals", json!({"fuel": 1400.0, "fuel_capacity": 1400.0}));

    let options = RunOptions { poll_interval: Duration::ZERO, ..RunOptions::default() };
    let fuel_res = execute_refuel(&mut fuel_client, FuelWanted::default(), &options, None)
        .await
        .expect("other_fuel must skip incompatible stack and load Array D-Fuel stack");
    assert_eq!(fuel_res["loads"], 1);
}

#[tokio::test]
async fn strain_is_escaped_only_once_its_grace_outgrows_that_of_a_change_of_system() {
    let dir = temp_dir("strain");
    let cfg = daemon_in(&dir, 2);
    let opts = RunOptions {
        poll_interval: Duration::ZERO,
        limits: SafetyLimits { self_character_id: Some(1000001), ..SafetyLimits::default() },
        ..RunOptions::default()
    };
    for (graces, escapes) in [([0.03, 0.17], 0), ([0.17, 0.30], 1)] {
        let mut client = MockClient::new();
        seed_real_stillness_combat_env(&mut client, true);
        client.set_default("list_ships", json!({"count": 0, "ships": []}));
        client.set_default(
            "get_vitals",
            json!({
                "capacitor": 257.0, "capacitor_capacity": 257.0, "fuel": 1400.0, "fuel_capacity": 1400.0,
                "hull_damage": 0.0, "hull_hp": 2100.0
            }),
        );
        client.set_default(
            "get_ship_state",
            json!({
                "ball_id": "9000000000000000001", "in_space": true, "position": [10_000.0, 0.0, 0.0],
                "solar_system_id": 30000002, "speed": 0.0
            }),
        );
        let strain = graces.map(|grace| {
            let effect = json!({
                "key": "temporal_drift", "name": "Strain", "armed": true, "grace": grace, "triggered": false
            });
            json!({"shell_points": 0.0, "shell_points_cap": 100.0, "effects": [effect]})
        });
        client.push_reply("get_shell_status", strain[0].clone());
        client.set_default("get_shell_status", strain[1].clone());
        let lined_up = json!({"aligned": true, "aligning": true, "off_rad": 0.001});
        client.push_reply("get_cast_status", json!({"arrival": null, "phase": null, "plot": null}));
        client.push_reply("get_cast_status", json!({"arrival": null, "phase": null, "plot": lined_up}));
        let arrival = json!({"outcome": "arrived"});
        client.set_default("get_cast_status", json!({"arrival": arrival, "phase": null, "plot": null}));
        let report = run_arbiter_daemon_session(
            &mut client,
            &cfg,
            &opts,
            0,
            EventSignals::new(),
            LeaseHeartbeat::new(),
        )
        .await
        .unwrap();
        let casts = client.history().iter().filter(|c| c.command == "cast_commit").count();
        assert_eq!((report.guard_escapes, casts as u64), (escapes, escapes), "{graces:?}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}


#[tokio::test]
async fn harvest_parked_ok_verifies_null_speed_ships_and_blocks_movers_or_excess_count() {
    let dir = temp_dir("harvest_parked_ok");
    let mission_path = dir.join("harvest.json");
    std::fs::write(
        &mission_path,
        r#"{
            "format": 1,
            "name": "Parked Harvest",
            "steps": [
                {
                    "do": "harvest",
                    "kind": "Ingot",
                    "stock": 1.0,
                    "yields": {"Tetrataenite": 1.0},
                    "max_cuts": 1,
                    "cut_s": 2,
                    "parked_ok": 12
                }
            ]
        }"#,
    )
    .unwrap();
    let stack_path = dir.join("stack.toml");
    std::fs::write(
        &stack_path,
        format!(
            "format = 1\n\n[[missions]]\nid = \"m-parked\"\npath = {:?}\npriority = 1\nenabled = true\n",
            mission_path.to_string_lossy()
        ),
    )
    .unwrap();

    // 1. Two `speed: null` parked players at 0.9 km and 1.2 km behind the ship (beam shoots +X;
    //    players sit along -X) with `parked_ok: 12` -> 2-sample position verification proves
    //    both stationary and harvest succeeds cleanly with 0 escapes!
    let mut client = MockClient::new();
    seed_real_stillness_combat_env(&mut client, true);
    client.set_default(
        "get_ship_state",
        json!({"ball_id": "9000000000000000001", "in_space": true, "position": [0.0, 0.0, 0.0], "solar_system_id": 30000001, "speed": 0.0}),
    );
    client.set_default(
        "get_vitals",
        json!({"capacitor": 257.0, "capacitor_capacity": 257.0, "fuel": 1400.0, "fuel_capacity": 1400.0, "hull_damage": 0.0, "hull_hp": 2100.0}),
    );
    client.set_default(
        "list_ships",
        json!({
            "count": 2,
            "ships": [
                {"ball_id": "9000000000000000701", "npc": false, "pilot_name": "ParkedOne", "distance": 900.0, "speed": null},
                {"ball_id": "9000000000000000702", "npc": false, "pilot_name": "ParkedTwo", "distance": 1200.0, "speed": null}
            ]
        }),
    );
    client.set_default(
        "list_nearby",
        json!({
            "objects": [
                {"ball_id": "9000000000000000710", "type_name": "Ingot", "category_name": "Asteroid", "distance": 900.0}
            ]
        }),
    );
    // Players sit at -X (behind ship), rock sits at +X (in front), so beam corridor is clear:
    // - Tick 1 build_live_world_state: 2 players (-X), 1 Ingot occluder (+X)
    // - execute_harvest verify_unknown_player_speeds: 2 players sample 1 (-X) + 2 players sample 2 (-X)
    // - execute_harvest target_pos: 1 Ingot (+X)
    // - Tick 2 build_live_world_state: 2 players (-X)
    let behind = json!({"direction": [-1.0, 0.0, 0.0], "distance": 1000.0, "centre_distance": 1000.0});
    let in_front = json!({"direction": [1.0, 0.0, 0.0], "distance": 900.0, "centre_distance": 900.0});
    client.push_reply("get_direction", behind.clone());
    client.push_reply("get_direction", behind.clone());
    client.push_reply("get_direction", in_front.clone());
    client.push_reply("get_direction", behind.clone());
    client.push_reply("get_direction", behind.clone());
    client.push_reply("get_direction", behind.clone());
    client.push_reply("get_direction", behind.clone());
    client.push_reply("get_direction", in_front.clone());
    client.set_default("get_direction", behind);
    client.set_default("list_charges", json!({"loaded": {"item_id": 1}, "available": []}));
    client.set_default("start_mining", json!({"ok": true}));
    client.set_default("stop_mining", json!({"ok": true}));
    client.set_default("take", json!({"ok": true}));
    client.set_default(
        "get_cast_status",
        json!({"arrival": null, "charging": false, "phase": null, "plot": null}),
    );
    // Before harvest: 0 Tetrataenite; after cut: 2 Tetrataenite.
    client.push_reply("list_cargo", json!({"items": []}));
    client.push_reply("list_cargo", json!({"items": []}));
    client.set_default(
        "list_cargo",
        json!({"items": [{"item_id": 1000000000799u64, "type_name": "Tetrataenite", "quantity": 2.0}]}),
    );

    let cfg = daemon_in(&dir, 2);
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
        &opts,
        0,
        EventSignals::new(),
        LeaseHeartbeat::new(),
    )
    .await
    .unwrap();
    assert_eq!(rep.guard_escapes, 0);
    assert_eq!(rep.stack_runs, 1, "harvest with parked_ok=12 must complete cleanly");
    assert!(client.history().iter().any(|c| c.command == "start_mining"));

    // 2. Unit check: when a `speed: null` ship moves 80 m between the two verification samples,
    //    `verify_unknown_player_speeds` derives speed >= 5 m/s and `evaluate_preflight` refuses!
    let mut move_client = MockClient::new();
    move_client.set_default(
        "get_ship_state",
        json!({"ball_id": "self-1", "in_space": true, "position": [0.0, 0.0, 0.0], "speed": 0.0}),
    );
    move_client.set_default(
        "list_ships",
        json!({"ships": [{"ball_id": "p-mover", "npc": false, "pilot_name": "MoverThree", "distance": 1120.0, "speed": null}]}),
    );
    move_client.push_reply(
        "get_direction",
        json!({"direction": [-1.0, 0.0, 0.0], "distance": 1200.0, "centre_distance": 1200.0}),
    );
    move_client.push_reply(
        "get_direction",
        json!({"direction": [-1.0, 0.0, 0.0], "distance": 1120.0, "centre_distance": 1120.0}),
    );
    let parked_limits = SafetyLimits {
        parked_ok: true,
        parked_ok_limit: Some(12),
        ..SafetyLimits::default()
    };
    let mut snap = gmind_mission::safety::snapshot_from_values(
        &json!({"ball_id": "self-1", "in_space": true, "position": [0.0, 0.0, 0.0], "speed": 0.0}),
        &json!({"external": 2.7, "internal": 150.0, "overheat_at": 500.0}),
        &json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
        &json!({"hull_hp": 2100.0, "hull_damage": 0.0}),
        &json!({"ships": [{"ball_id": "p-mover", "npc": false, "pilot_name": "MoverThree", "distance": 1200.0, "speed": null}]}),
        &parked_limits,
    );
    let mut samples = std::collections::HashMap::new();
    gmind_mission::safety::verify_unknown_player_speeds(
        &mut move_client,
        &mut snap,
        &mut samples,
        Duration::ZERO,
    )
    .await;
    assert!(snap.nearby_players[0].speed_known);
    assert!(snap.nearby_players[0].speed_mps >= 50.0);
    assert!(
        !gmind_mission::safety::evaluate_preflight(&snap, &parked_limits).is_safe(),
        "moving player detected via 2-sample delta must be refused even under parked_ok=12"
    );

    // 3. Exceeding `parked_ok` count refuses even when all ships are stationary.
    let tight_limits = SafetyLimits {
        parked_ok: true,
        parked_ok_limit: Some(1),
        ..SafetyLimits::default()
    };
    let crowd_snap = gmind_mission::safety::snapshot_from_values(
        &json!({"ball_id": "self-1", "in_space": true, "position": [0.0, 0.0, 0.0], "speed": 0.0}),
        &json!({"external": 2.7, "internal": 150.0, "overheat_at": 500.0}),
        &json!({"shell_points": 0.0, "shell_points_cap": 100.0}),
        &json!({"hull_hp": 2100.0, "hull_damage": 0.0}),
        &json!({
            "ships": [
                {"ball_id": "p-1", "npc": false, "pilot_name": "ParkedOne", "distance": 900.0, "speed": 0.0},
                {"ball_id": "p-2", "npc": false, "pilot_name": "ParkedTwo", "distance": 1200.0, "speed": 0.0}
            ]
        }),
        &tight_limits,
    );
    assert!(
        !gmind_mission::safety::evaluate_preflight(&crowd_snap, &tight_limits).is_safe(),
        "2 parked ships must be refused when parked_ok=1"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn emptying_stack_clears_completed_mission_so_re_adding_same_id_reruns_it() {
    let dir = temp_dir("stack_rerun_same_id");
    let mission_path = dir.join("wait.json");
    std::fs::write(&mission_path, declared(r#"[{"do": "wait", "seconds": 0}]"#)).unwrap();
    let stack_path = dir.join("stack.toml");
    let full_stack = format!(
        "format = 1\n\n[[missions]]\nid = \"m-repeat\"\npath = {:?}\npriority = 1\n",
        mission_path.to_string_lossy()
    );
    std::fs::write(&stack_path, &full_stack).unwrap();

    let mut client = MockClient::new();
    seed_real_stillness_combat_env(&mut client, true);
    client.set_default("list_ships", json!({"count": 0, "ships": []}));
    client.set_default(
        "get_vitals",
        json!({"capacitor": 257.0, "capacitor_capacity": 257.0, "fuel": 1400.0, "fuel_capacity": 1400.0, "hull_damage": 0.0, "hull_hp": 2100.0}),
    );
    client.set_default(
        "get_cast_status",
        json!({"arrival": null, "charging": false, "phase": null, "plot": null}),
    );

    let mut cfg = daemon_in(&dir, 2);
    let opts = RunOptions {
        poll_interval: Duration::ZERO,
        limits: SafetyLimits {
            self_character_id: Some(1000001),
            ..SafetyLimits::default()
        },
        ..RunOptions::default()
    };

    // Session 1: runs `m-repeat` once and records it in `completed_missions`.
    let rep1 = run_arbiter_daemon_session(
        &mut client,
        &cfg,
        &opts,
        0,
        EventSignals::new(),
        LeaseHeartbeat::new(),
    )
    .await
    .unwrap();
    assert_eq!(rep1.stack_runs, 1);

    // Session 2: with `m-repeat` STILL in stack.toml, restarting does NOT re-run it.
    let rep2 = run_arbiter_daemon_session(
        &mut client,
        &cfg,
        &opts,
        0,
        EventSignals::new(),
        LeaseHeartbeat::new(),
    )
    .await
    .unwrap();
    assert_eq!(rep2.stack_runs, 0, "completed mission left in stack.toml must not re-run");

    // Session 3: empty stack.toml -> prunes `m-repeat` from `completed_missions`.
    std::fs::write(&stack_path, "format = 1\nmissions = []\n").unwrap();
    cfg.max_ticks = 1;
    let _ = run_arbiter_daemon_session(
        &mut client,
        &cfg,
        &opts,
        0,
        EventSignals::new(),
        LeaseHeartbeat::new(),
    )
    .await
    .unwrap();

    // Session 4: re-add the exact same `m-repeat` ID and mission file -> MUST run again!
    std::fs::write(&stack_path, &full_stack).unwrap();
    cfg.max_ticks = 2;
    let rep4 = run_arbiter_daemon_session(
        &mut client,
        &cfg,
        &opts,
        0,
        EventSignals::new(),
        LeaseHeartbeat::new(),
    )
    .await
    .unwrap();
    assert_eq!(
        rep4.stack_runs, 1,
        "re-adding the same mission ID after removing it from stack.toml must re-run it"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn cast_refuses_unreachable_arrival_zero_destination_and_enforces_split_fuel_budget() {
    // 1. Live m6i reproduction: point quotes arrival=0.0, break_chance=1.0 well inside ship reach
    //    (e.g. Stargate exclusion zone). Must fail at once, without any cast.
    let mut blocked_client = MockClient::new();
    seed_real_stillness_combat_env(&mut blocked_client, true);
    blocked_client.set_default("list_ships", json!({"count": 0, "ships": []}));
    blocked_client.set_default(
        "get_ship_state",
        json!({"ball_id": "9000000000000000001", "in_space": true, "position": [0.0, 0.0, 0.0], "solar_system_id": 30000001, "speed": 0.0}),
    );
    let blocked = json!({
        "castable": true,
        "arrival": 0.0,
        "break_chance": 1.0,
        "break_warning": true,
        "fuel_kg": 163.0,
        "fuel_held_kg": 1400.0,
        "reaches": {
            "charge": 4.1e16,
            "cistern": 8.9e16,
            "fathom": 1.7e16,
            "lantern_rating": 1.5e18
        },
        "warning": "This cast is sure to break on the way (arrival 0.0)"
    });
    // Only half way there nothing is in the way. The places beside the point are in the same zone.
    blocked_client.push_reply("get_cast_quote", blocked.clone());
    blocked_client.push_reply(
        "get_cast_quote",
        json!({"castable": true, "arrival": 1.0, "fuel_kg": 163.0, "fuel_held_kg": 1400.0}),
    );
    blocked_client.set_default("get_cast_quote", blocked);

    let steps = parse_mission_str(
        r#"[{"do": "cast", "point": [50000000000.0, 0.0, 0.0], "refuel": false}]"#,
    )
    .unwrap();
    let err = run_mission(
        &mut blocked_client,
        &steps,
        &RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        },
    )
    .await
    .expect_err("arrival=0.0 / break_chance=1.0 inside reach must fail at once without splitting");
    assert!(
        err.to_string().contains("cast destination unreachable"),
        "unexpected error: {err:#}"
    );
    let casts = |client: &MockClient| client.history().iter().filter(|c| c.command == "cast_commit").count();
    assert_eq!(casts(&blocked_client), 0, "unreachable destination must commit 0 split hops");

    // 2. Fuel budget cap: partial-risk cast where 2 split legs (2 * 165 = 330 kg) would leave
    //    only 170 kg (< 200 kg escape reserve) out of 500 kg held must refuse without committing!
    let mut low_fuel_client = MockClient::new();
    seed_real_stillness_combat_env(&mut low_fuel_client, true);
    low_fuel_client.set_default("list_ships", json!({"count": 0, "ships": []}));
    low_fuel_client.set_default(
        "get_ship_state",
        json!({"ball_id": "9000000000000000001", "in_space": true, "position": [0.0, 0.0, 0.0], "solar_system_id": 30000001, "speed": 0.0}),
    );
    low_fuel_client.push_reply(
        "get_cast_quote",
        json!({"castable": true, "arrival": 1.0, "miss_chance": 0.20, "fuel_kg": 165.0, "fuel_held_kg": 500.0}),
    );
    low_fuel_client.set_default(
        "get_cast_quote",
        json!({"castable": true, "arrival": 1.0, "break_chance": 0.0, "fuel_kg": 165.0, "fuel_held_kg": 500.0}),
    );
    let err2 = run_mission(
        &mut low_fuel_client,
        &steps,
        &RunOptions {
            poll_interval: Duration::ZERO,
            ..RunOptions::default()
        },
    )
    .await
    .expect_err("split exceeding escape fuel reserve must refuse without committing leg 1");
    assert!(
        err2.to_string().contains("escape reserve"),
        "unexpected error: {err2:#}"
    );
    assert!(
        !low_fuel_client.history().iter().any(|c| c.command == "cast_plot"),
        "over-budget split must commit 0 split hops"
    );
}

#[tokio::test]
async fn resolve_assembly_by_name_and_ship_item_id_wires_dock_board_panel_steps_and_lint() {
    use gmind_mission::lint::{LintOptions, lint_steps};
    use gmind_mission::mission::parse_mission_doc_str;
    use gmind_mission::resolve::resolve_assembly;

    let mut client = MockClient::new();
    seed_real_stillness_combat_env(&mut client, true);
    // Simulate a post-restart session where live ball_ids rotated (both string and integer forms).
    client.set_default(
        "list_ships",
        json!({
            "count": 2,
            "ships": [
                {
                    "ball_id": "9000000000000000801",
                    "name": "Depot Hull",
                    "type_name": "Assembly",
                    "ship_item_id": 1000000000888u64,
                    "owner_id": 1000001,
                    "pilot_id": null,
                    "npc": false,
                    "distance": 1200.0,
                    "speed": null
                },
                {
                    "ball_id": 9000000000000000802u64,
                    "name": "Relay Hull",
                    "type_name": "Assembly",
                    "ship_item_id": 1000000000889u64,
                    "owner_id": 1000001,
                    "pilot_id": null,
                    "npc": false,
                    "distance": 1800.0,
                    "speed": null
                }
            ]
        }),
    );
    client.set_default(
        "get_assembly_panel",
        json!({
            "main_power": false,
            "modules": [
                {
                    "module_id": 1000000000901u64,
                    "type_name": "Mass Displacement Shield",
                    "power": "offline",
                    "may_online": true,
                    "may_offline": false
                }
            ]
        }),
    );
    client.set_default(
        "get_direction",
        json!({"direction": [1.0, 0.0, 0.0], "centre_distance": 1230.0, "distance": 1200.0}),
    );
    client.set_default("dock", json!({"issued": true, "pending": true}));
    client.set_default("get_dock_status", json!({"docked": true}));
    client.set_default("undock", json!({"ok": true}));
    client.set_default("board_ship", json!({"settled": true}));
    client.set_default("set_assembly_power", json!({"ok": true}));
    client.set_default("set_assembly_module_online", json!({"power": "online"}));

    // 1. Direct resolve_assembly by name (string ball_id) and by ship_item_id (integer ball_id).
    let by_name = resolve_assembly(&mut client, Some("depot hull"), None, None)
        .await
        .unwrap();
    assert_eq!(by_name.ball_id, "9000000000000000801");
    assert!(!by_name.piloted);

    let by_id = resolve_assembly(&mut client, None, Some(1000000000889), None)
        .await
        .unwrap();
    assert_eq!(by_id.ball_id, "9000000000000000802");
    assert_eq!(by_id.name, "Relay Hull");
    let missed = resolve_assembly(&mut client, Some("Far Hull"), None, None).await.unwrap_err().to_string();
    assert!(missed.starts_with("no assembly \"Far Hull\" in view.") && missed.contains("travel to a point"), "{missed}");

    // 2. Execute typed dock, set_assembly_power, set_assembly_module_online, and board_ship.
    let steps = parse_mission_str(
        r#"[
            {"do": "flight", "to": "dock", "target": {"assembly": "Depot Hull"}, "stay": false},
            {"do": "set_assembly_power", "target": {"ship_item_id": 1000000000889}, "on": true},
            {"do": "set_assembly_module_online", "target": {"assembly": "Depot Hull"}, "module": "Mass Displacement Shield", "online": true},
            {"do": "board_ship", "target": {"assembly": "Depot Hull"}, "allow_no_hatch": true}
        ]"#,
    )
    .unwrap();
    // Strict lint accepts assembly / ship_item_id targets with zero non_portable_id errors.
    let strict_clean = lint_steps(steps.clone(), LintOptions { strict: true });
    assert!(
        !strict_clean
            .diagnostics
            .iter()
            .any(|d| d.code == "non_portable_id"),
        "assembly/ship_item_id targets must not trigger non_portable_id: {:?}",
        strict_clean.diagnostics
    );

    let report = run_mission(
        &mut client,
        &steps,
        &RunOptions {
            poll_interval: Duration::ZERO,
            limits: SafetyLimits {
                self_character_id: Some(1000001),
                ..SafetyLimits::default()
            },
            ..RunOptions::default()
        },
    )
    .await
    .expect("typed Assembly steps must resolve live ball_ids and execute cleanly");
    assert_eq!(report.steps.len(), 4);

    let hist = client.history();
    let dock_call = hist.iter().find(|c| c.command == "dock").unwrap();
    assert_eq!(dock_call.arguments["ball_id"], json!(9000000000000000801u64));
    let power_call = hist
        .iter()
        .find(|c| c.command == "set_assembly_power")
        .unwrap();
    assert_eq!(power_call.arguments["ball_id"], json!(9000000000000000802u64));
    assert_eq!(power_call.arguments["on"], json!(true));
    let mod_call = hist
        .iter()
        .find(|c| c.command == "set_assembly_module_online")
        .unwrap();
    assert_eq!(mod_call.arguments["ball_id"], json!(9000000000000000801u64));
    assert_eq!(mod_call.arguments["module_id"], json!(1000000000901u64));
    assert_eq!(mod_call.arguments["online"], json!(true));
    let board_call = hist.iter().find(|c| c.command == "board_ship").unwrap();
    assert_eq!(board_call.arguments["ball_id"], json!(9000000000000000801u64));

    // 3. Lint warns/errors on hardcoded Assembly ball_ids in typed AND raw call steps.
    let bad_steps = parse_mission_str(
        r#"[
            {"do": "board_ship", "target": "9000000000000000801"},
            {"do": "set_assembly_power", "target": "9000000000000000801", "on": true},
            {"do": "call", "command": "get_assembly_panel", "arguments": {"ball_id": 9000000000000000801}}
        ]"#,
    )
    .unwrap();
    let bad_lint = lint_steps(bad_steps, LintOptions { strict: true });
    let id_diags: Vec<_> = bad_lint
        .diagnostics
        .iter()
        .filter(|d| d.code == "non_portable_id")
        .collect();
    assert_eq!(
        id_diags.len(),
        3,
        "expected non_portable_id on all 3 hardcoded Assembly ball_id steps: {:?}",
        bad_lint.diagnostics
    );

    // 4. JSON round-trip for Assembly steps and targets.
    let json_src = r#"{
        "name": "Assembly Ops",
        "steps": [
            {"do": "flight", "to": "dock", "target": {"assembly": "Depot Hull"}, "stay": true},
            {"do": "set_assembly_power", "target": {"ship_item_id": 1000000000889}, "on": true},
            {"do": "set_assembly_module_online", "target": {"assembly": "Depot Hull"}, "module": "Mass Displacement Shield", "online": true},
            {"do": "board_ship", "target": {"assembly": "Depot Hull"}}
        ]
    }"#;
    let parsed_doc = parse_mission_doc_str(json_src).unwrap();
    let reparsed = parse_mission_doc_str(&serde_json::to_string(&parsed_doc).unwrap()).unwrap();
    assert_eq!(parsed_doc.steps, reparsed.steps);
}
